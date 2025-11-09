# FastAPI LangChain Starter

An opinionated FastAPI template that demonstrates text-generation workflows powered by LangChain. The service exposes single, batch, and tool-enabled generation endpoints with configurable personas and OpenAI model options.

---

## Features

- **Configurable pipelines** – switch model, temperature, and prompt persona (`friendly`, `formal`, `expert`) per request.
- **Batch generation** – submit multiple prompts in one call and receive ordered responses.
- **Tool-enabled agent** – the `/generate/tools` endpoint uses a LangChain agent with a demo `fetch_city_weather` tool (returns a hard-coded 14 °C reading for the supplied zipcode).
- **Health & discovery endpoints** – inspect supported models, prompt styles, and default configuration via API.
- **Caching** – LangChain runnables are cached to reduce latency when reusing identical configurations.

---

## Getting Started

1. **Create & activate a virtual environment (recommended)**

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate
   ```

2. **Install dependencies**

   ```powershell
   pip install -r requirements.txt
   ```

3. **Configure OpenAI credentials**

   The app expects `OPENAI_API_KEY` in the environment.

   ```powershell
   $env:OPENAI_API_KEY = "<your-openai-key>"
   ```

4. **Run the API**

   ```powershell
   uvicorn app.main:app --reload
   ```

   Interactive docs are available at `http://127.0.0.1:8000/docs`.

---

## Key Endpoints

| Method | Path                | Description                                                |
|--------|---------------------|------------------------------------------------------------|
| GET    | `/`                 | Service overview and endpoint list.                       |
| GET    | `/health`           | Health status with default config and available models.   |
| GET    | `/models`           | Metadata describing supported OpenAI chat models.         |
| POST   | `/generate`         | Single prompt generation (accepts optional `config`).     |
| POST   | `/generate/batch`   | Batch prompts using a shared configuration.               |
| POST   | `/generate/tools`   | Tool-enabled agent; can invoke `fetch_city_weather`.      |

### Request Examples

**Single prompt**

```json
POST /generate
{
  "query": "Summarise LangChain in one sentence.",
  "config": {
    "model_name": "gpt-4o-mini",
    "temperature": 0.2,
    "style": "friendly"
  }
}
```

**Batch prompts**

```json
POST /generate/batch
{
  "queries": [
    "Give me a todo list for setting up FastAPI.",
    "Explain async/await in Python."
  ]
}
```

**Tool-enabled prompt**

```json
POST /generate/tools
{
  "query": "Check the weather for zipcode 02111 and then give me outfit advice."
}
```

---

## Project Structure

```
app/
  main.py        # FastAPI application and LangChain integration
requirements.txt
```

---

## Development Tips

- The LangChain agent API changed significantly in v1.0. The project includes compatibility shims so `/generate/tools` works with both legacy `AgentExecutor` flows and the new graph-based `create_agent`.
- Add real tools by defining functions (or classes) and decorating them with `@tool`, then append to `AVAILABLE_TOOLS`.
- Consider adding automated tests for request/response models and endpoint behavior as the project evolves.

---

## License

This project is provided as-is for educational purposes. Adapt, extend, and integrate into your own stack as needed.


