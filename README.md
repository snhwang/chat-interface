# Remote LLM Chat Interface

A FastAPI-based web chat interface for interacting with remote LLM servers (like Ollama or similar OpenAI-compatible endpoints).

## Features

- Web-based chat interface with conversation history management
- Support for multimodal messages (text + images)
- Conversation history summarization to manage context length
- RESTful API for chat interactions
- Customizable temperature and history length settings

## Requirements

See `requirements.txt` for dependencies:
- FastAPI
- Uvicorn
- Pydantic
- Requests
- Jinja2

## Installation

1. Clone this repository
2. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Configuration

Set the `LLM_BASE_URL` environment variable to point to your LLM server:

```bash
export LLM_BASE_URL=http://localhost:8355/v1  # Default
```

Common examples:
- Ollama: `http://localhost:11434/v1`
- OpenAI-compatible local server: `http://localhost:8355/v1`

## Running

Start the server:

```bash
python main.py
```

Or with Uvicorn directly:

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Then open your browser to `http://localhost:8000`

## Project Structure

```
chat-interface/
├── main.py           # FastAPI application
├── requirements.txt  # Python dependencies
├── templates/
│   └── index.html   # Web interface
└── README.md        # This file
```

## License

MIT
