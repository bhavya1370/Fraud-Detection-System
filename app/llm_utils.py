import httpx
import json

OLLAMA_URL = "http://localhost:11434/api/generate"
LLM_MODEL = "llama3.2"

async def async_generate_llm_explanation(prediction: str, probability: float, transaction: dict):
    """
    Ask the LLM (via Ollama) to explain why the ML model predicted fraud or legitimate.
    Includes debug print statements for tracing each step.
    """
    print("[DEBUG] Starting LLM explanation generation...")
    print(f"[DEBUG] Prediction: {prediction}, Probability: {probability:.2f}")

    # Build prompt
    prompt = f"""
    You are an AI fraud analyst.

    A transaction was classified as **{prediction}** (probability: {probability:.2f}).

    Transaction details:
    {json.dumps(transaction, indent=2)}

    Explain in clear, professional language:
    1. Possible reasons for this classification.
    2. Key risk indicators.
    3. Suggested next steps (e.g., verify user, block card, etc.).
    """
    print("[DEBUG] Prompt successfully built.")
    print(f"[DEBUG] Prompt preview (first 200 chars):\n{prompt[:200]}...\n")

    async with httpx.AsyncClient(timeout=60) as client:
        try:
            print(f"[DEBUG] Sending POST request to Ollama at {OLLAMA_URL}")
            payload = {"model": LLM_MODEL, "prompt": prompt, "stream": False}
            print(f"[DEBUG] Payload keys: {list(payload.keys())}")

            response = await client.post(OLLAMA_URL, json=payload)
            print(f"[DEBUG] Response status: {response.status_code}")

            response.raise_for_status()

            try:
                data = response.json()
                print("[DEBUG] JSON response parsed successfully.")
                print(f"[DEBUG] Response keys: {list(data.keys())}")
            except Exception as json_err:
                print(f"[DEBUG] Failed to parse JSON response: {json_err}")
                print(f"Raw response text:\n{response.text}")
                return f"Could not parse LLM response: {json_err}"

            explanation = data.get("response", "").strip()
            print(f"[DEBUG] Extracted explanation (first 150 chars): {explanation[:150]}...")
            print("[DEBUG] LLM explanation generation complete.")
            return explanation or "No explanation returned by the model."

        except httpx.RequestError as req_err:
            print(f"[DEBUG] HTTP request error: {req_err}")
            return f"Could not contact LLM (network error): {req_err}"

        except httpx.HTTPStatusError as status_err:
            print(f"[DEBUG] HTTP status error: {status_err.response.status_code}")
            print(f"Response content: {status_err.response.text}")
            return f"LLM API returned an error: {status_err.response.text}"

        except Exception as e:
            print(f"[DEBUG] Unexpected error in LLM call: {e}")
            return f"Could not contact LLM: {e}"
