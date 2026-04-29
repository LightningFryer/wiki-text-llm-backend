# GPT WikiText-2 — FastAPI Backend

## Setup

```bash
pip install -r requirements.txt
```

Place your `gpt_wikitext2.pt` checkpoint in the same directory, then:

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Or point to a checkpoint elsewhere:

```bash
CHECKPOINT_PATH=/path/to/gpt_wikitext2.pt uvicorn main:app --host 0.0.0.0 --port 8000
```

## Endpoints

| Method | Path        | Description                        |
|--------|-------------|------------------------------------|
| GET    | `/`         | Ping                               |
| GET    | `/health`   | Model info + device                |
| POST   | `/generate` | Generate text from a prompt        |
| GET    | `/docs`     | Interactive Swagger UI (free)      |

## Example request

```bash
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "The history of the Roman Empire",
    "max_new_tokens": 200,
    "temperature": 0.8,
    "top_k": 50
  }'
```

## Example response

```json
{
  "prompt": "The history of the Roman Empire",
  "generated": " began with the founding of the city ...",
  "full_text": "The history of the Roman Empire began with the founding of the city ...",
  "tokens_generated": 200
}
```

## Frontend usage (JS fetch)

```js
const res = await fetch('http://localhost:8000/generate', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({
    prompt: userInput,
    max_new_tokens: 200,
    temperature: 0.8,
    top_k: 50,
  }),
});
const data = await res.json();
console.log(data.generated);
```