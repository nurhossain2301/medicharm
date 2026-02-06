import json
from openai import OpenAI
from tqdm import tqdm

client = OpenAI()

INPUT_FILE = "respiration/model_using_postcce/surrogate_model/gpt_surrogate_inputs_test.jsonl"      # or .json
OUTPUT_FILE = "gptMini_outputs_train.jsonl"

def build_prompt(respiration_features, shap_values, model_prediction):
    return f"""
You are an expert in physiological signal interpretation and mindfulness research.

Below are respiration-derived features extracted from a meditation session,
along with SHAP values indicating the contribution of the most important features
to the model's prediction.

Respiration Features (15 total):
{json.dumps(respiration_features, separators=(",", ":"))}

Top Contributing Features (SHAP values):
{json.dumps(shap_values, separators=(",", ":"))}

Model Prediction:
{model_prediction}

Task:
Write a short 3–4 sentence summary.

First, summarize a few representative respiration features
(e.g., average breathing rate, median breathing rate,
inhale–exhale duration, or respiration variability)
and explicitly include their numerical values.

Then, explain how the most important features influenced
the predicted session quality.

If the information is ambiguous or conflicting, still provide a brief,
cautious summary using the most reliable respiration features and
explicitly note uncertainty rather than omitting the response.

Focus on physiological interpretation, avoid technical jargon,
and write in a calm, user-facing tone.

Only report numerical values that are explicitly provided above. Do not mention SHAP value.
""".strip()



def load_sessions(path):
    """Supports both JSON and JSONL"""
    sessions = []
    with open(path, "r") as f:
        first_char = f.read(1)
        f.seek(0)
        if first_char == "[":
            sessions = json.load(f)
        else:
            sessions = [json.loads(line) for line in f]
    return sessions

def clean_numbers(d):
    return {k: round(float(v), 2) for k, v in d.items()}
def run_gpt_mini(input_path, output_path):
    sessions = load_sessions(input_path)

    with open(output_path, "w") as fout:
        for s in tqdm(sessions, desc="Generating GPT-5-mini summaries"):
            try:
                prompt = build_prompt(
                    clean_numbers(s["respiration_features"]),
                    clean_numbers(s["shap_values"]),
                    s["model_prediction"]
                )
                print(prompt)
                exit()
                response = client.chat.completions.create(
                    model="gpt-4o",
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.4,
                    max_completion_tokens=220
                )

                summary = response.choices[0].message.content.strip()
                if not summary:
                    summary = "[EMPTY_COMPLETION]"
                # print("summary, ", summary)
            except Exception as e:
                summary = f"[ERROR] {str(e)}"

            fout.write(json.dumps({
                "session_id": s["session_id"],
                "gpt_summary": summary
            }) + "\n")

    print(f"Saved GPT-5-mini outputs to {output_path}")


if __name__ == "__main__":
    run_gpt_mini(INPUT_FILE, OUTPUT_FILE)