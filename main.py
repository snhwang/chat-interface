from fastapi import FastAPI, Request, Response, Cookie
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from typing import List, Optional, Dict
import requests
import json
import re
import uuid
import os

app = FastAPI(title="Remote LLM Chat Interface")

# --- Configuration ---
# Set LLM_BASE_URL environment variable to point to your LLM server
# Example: LLM_BASE_URL=http://your-server:8355/v1
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:8355/v1")

# --- Conversation Models ---
class Message(BaseModel):
    role: str  # "user", "assistant", or "system"
    content: str
    images: Optional[List[dict]] = Field(
        default=None,
        description="List of image data for multimodal messages"
    )

class ConversationHistory(BaseModel):
    messages: List[Message] = []
    summary: Optional[str] = None  # Evolving summary of older messages

# --- Conversation Store and Settings ---
conversation_store: Dict[str, ConversationHistory] = {}

# Conversation management settings
MAX_HISTORY_LENGTH = 20  # Default max messages to keep in active history
SUMMARY_TRIGGER_LENGTH = 15  # Trigger summarization when exceeding this
KEEP_RECENT_MESSAGES = 10  # Keep this many recent messages after summarization
templates = Jinja2Templates(directory="templates")

class ImageData(BaseModel):
    base64: str
    type: str

class ChatRequest(BaseModel):
    message: str
    temperature: float = 0.7
    images: Optional[List[ImageData]] = []
    history_length: int = 10  # Number of recent messages to include in context
    include_history: bool = True  # Whether to include conversation history

async def summarize_conversation_history(
    history: List[Message],
    temperature: float = 0.3
) -> Optional[str]:
    """Summarize older conversation history to create an evolving summary."""
    if not history:
        return None

    # Build history text for summarization
    history_text = ""
    for msg in history:
        if msg.role == "system":
            continue
        role_label = "User" if msg.role == "user" else "Assistant"
        msg_content = str(msg.content) if msg.content else ""
        # Truncate long messages for summary
        if len(msg_content) > 500:
            msg_content = msg_content[:500] + "..."
        history_text += f"{role_label}: {msg_content}\n"

    if not history_text.strip():
        return None

    summary_prompt = (
        "Summarize the key points of this conversation concisely. "
        "Focus on main topics discussed, questions asked, and important information exchanged. "
        "Keep the summary under 200 words.\n\n"
        f"Conversation:\n{history_text.strip()}\n\n"
        "Summary:"
    )

    try:
        url = f"{LLM_BASE_URL}/chat/completions"

        # Get model name
        try:
            models_url = f"{LLM_BASE_URL}/models"
            models_response = requests.get(models_url, timeout=5)
            if models_response.status_code == 200:
                models_data = models_response.json()
                model_name = models_data["data"][0]["id"]
            else:
                model_name = "default"
        except:
            model_name = "default"

        data = {
            "model": model_name,
            "messages": [
                {"role": "user", "content": summary_prompt}
            ],
            "temperature": temperature,
            "max_tokens": 300
        }

        response = requests.post(url, json=data, timeout=60)

        if response.status_code == 200:
            result = response.json()
            if "choices" in result and len(result["choices"]) > 0:
                return result["choices"][0]["message"]["content"].strip()

        return None
    except Exception as e:
        print(f"Error summarizing conversation: {e}")
        return None


def build_messages_with_history(
    current_message: str,
    message_content,
    conversation: ConversationHistory,
    history_length: int,
    include_history: bool
) -> List[dict]:
    """Build the messages array including conversation history."""
    messages = []

    # Add summary as system message if it exists
    if conversation.summary and include_history:
        messages.append({
            "role": "system",
            "content": f"Previous conversation summary: {conversation.summary}"
        })

    # Add recent history
    if include_history and conversation.messages:
        # Get recent messages up to history_length
        recent_messages = conversation.messages[-history_length:] if history_length > 0 else []

        for msg in recent_messages:
            msg_dict = {"role": msg.role, "content": msg.content}
            messages.append(msg_dict)

    # Add current message
    messages.append({
        "role": "user",
        "content": message_content
    })

    return messages


@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/chat")
async def chat(
    chat_request: ChatRequest,
    response: Response,
    session_id: Optional[str] = Cookie(None)
):
    try:
        # --- Session Management ---
        if not session_id:
            session_id = str(uuid.uuid4())
            response.set_cookie(
                key="session_id",
                value=session_id,
                max_age=3600 * 24 * 7,  # 7 days
                httponly=False,
                samesite='lax',
                path='/'
            )

        # Initialize conversation store for this session if needed
        if session_id not in conversation_store:
            conversation_store[session_id] = ConversationHistory(messages=[])

        conversation = conversation_store[session_id]

        has_images = chat_request.images and len(chat_request.images) > 0

        url = f"{LLM_BASE_URL}/chat/completions"
        headers = {"Content-Type": "application/json"}

        # Build message content
        if has_images:
            # Multimodal message with images
            content = []

            # Add images first
            for img in chat_request.images:
                content.append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{img.type};base64,{img.base64}"
                    }
                })

            # Add text
            content.append({
                "type": "text",
                "text": chat_request.message
            })

            message_content = content
        else:
            # Text-only message
            message_content = chat_request.message

        # Get model name dynamically from the server
        try:
            models_url = f"{LLM_BASE_URL}/models"
            models_response = requests.get(models_url, timeout=5)
            if models_response.status_code == 200:
                models_data = models_response.json()
                model_name = models_data["data"][0]["id"]
            else:
                model_name = "default"
        except:
            model_name = "default"

        # Check if this is a thinking model that needs /think appended
        thinking_models = ["Nemotron-Cascade", "Thinking"]
        is_thinking_model = any(t in model_name for t in thinking_models)

        # For thinking models, append " /think" to the user message
        if is_thinking_model and isinstance(message_content, str):
            if not message_content.rstrip().endswith("/think"):
                message_content = message_content + " /think"
        elif is_thinking_model and isinstance(message_content, list):
            # For multimodal, append to the text content
            for item in message_content:
                if item.get("type") == "text":
                    if not item["text"].rstrip().endswith("/think"):
                        item["text"] = item["text"] + " /think"

        # Build messages with conversation history
        messages = build_messages_with_history(
            current_message=chat_request.message,
            message_content=message_content,
            conversation=conversation,
            history_length=chat_request.history_length,
            include_history=chat_request.include_history
        )

        data = {
            "model": model_name,
            "messages": messages,
            "temperature": chat_request.temperature,
            "max_tokens": 2048
        }

        api_response = requests.post(url, headers=headers, json=data, timeout=900)

        if api_response.status_code == 200:
            result = api_response.json()
            if "choices" in result and len(result["choices"]) > 0:
                generated_text = result["choices"][0]["message"]["content"]

                # Parse thinking blocks from models like Nemotron-Cascade
                thinking = None
                think_match = re.search(r'<think>(.*?)</think>', generated_text, re.DOTALL)
                if think_match:
                    thinking = think_match.group(1).strip()
                    # Remove thinking block from main response
                    generated_text = re.sub(r'<think>.*?</think>\s*', '', generated_text, flags=re.DOTALL).strip()

                # --- Update Conversation History ---
                # Store user message (text only, images not stored in history)
                conversation.messages.append(
                    Message(role="user", content=chat_request.message)
                )
                # Store assistant response
                conversation.messages.append(
                    Message(role="assistant", content=generated_text)
                )

                # --- Summarization when history gets too long ---
                if len(conversation.messages) > SUMMARY_TRIGGER_LENGTH:
                    # Messages to summarize (older ones)
                    messages_to_summarize = conversation.messages[:-KEEP_RECENT_MESSAGES]
                    # Keep recent messages
                    recent_messages = conversation.messages[-KEEP_RECENT_MESSAGES:]

                    if messages_to_summarize:
                        # Generate summary of older messages
                        new_summary = await summarize_conversation_history(
                            messages_to_summarize
                        )

                        if new_summary:
                            # Combine with existing summary if present
                            if conversation.summary:
                                conversation.summary = f"{conversation.summary}\n\nMore recent: {new_summary}"
                            else:
                                conversation.summary = new_summary

                        # Keep only recent messages
                        conversation.messages = recent_messages

                response_data = {
                    "message": generated_text,
                    "sender": "assistant",
                    "session_id": session_id
                }
                if thinking:
                    response_data["thinking"] = thinking
                return response_data
            else:
                return {"message": "No response from model", "sender": "error"}
        else:
            return {"message": f"Error: {api_response.status_code} - {api_response.text}", "sender": "error"}

    except requests.exceptions.RequestException as e:
        return {"message": f"Connection error: {str(e)}", "sender": "error"}
    except Exception as e:
        return {"message": f"Unexpected error: {str(e)}", "sender": "error"}

@app.post("/clear-history")
async def clear_history(
    response: Response,
    session_id: Optional[str] = Cookie(None)
):
    """Clear the conversation history for a session."""
    if not session_id:
        session_id = str(uuid.uuid4())
        response.set_cookie(
            key="session_id",
            value=session_id,
            max_age=3600 * 24 * 7,
            httponly=False,
            samesite='lax',
            path='/'
        )

    # Reset conversation history
    conversation_store[session_id] = ConversationHistory(messages=[])

    return {
        "status": "success",
        "message": "Conversation history cleared",
        "session_id": session_id
    }


@app.get("/history")
async def get_history(
    response: Response,
    session_id: Optional[str] = Cookie(None)
):
    """Get the conversation history for a session."""
    if not session_id:
        session_id = str(uuid.uuid4())
        response.set_cookie(
            key="session_id",
            value=session_id,
            max_age=3600 * 24 * 7,
            httponly=False,
            samesite='lax',
            path='/'
        )
        return {"messages": [], "summary": None, "session_id": session_id}

    conversation = conversation_store.get(session_id, ConversationHistory(messages=[]))

    # Convert messages to dict format
    messages = []
    for msg in conversation.messages:
        messages.append({
            "role": msg.role,
            "content": msg.content
        })

    return {
        "messages": messages,
        "summary": conversation.summary,
        "session_id": session_id
    }


@app.get("/health")
async def health_check():
    return {"status": "healthy", "llm_base_url": LLM_BASE_URL}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8005, reload=True)
