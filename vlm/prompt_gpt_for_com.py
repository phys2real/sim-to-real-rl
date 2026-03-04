import os
import sys
import re
import base64
import json
import math
import time
import csv
import random
from typing import List, Tuple, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
from getpass import getpass
from openai import OpenAI, BadRequestError, RateLimitError, APIStatusError

PROMPT = """Here is an image of my object.
The object's bottom edge is -1, the object's top edge is +1, and the object's midpoint is 0 on the up-down axis.
Based on the shape, volume distribution, and apparent materials in the image,
please estimate the overall center of mass position along this axis.
Use the visual evidence to infer relative contributions.
Give me a single numerical COM estimate along with an uncertainty estimate (sigma) and explain your reasoning.

Please end your response with:
COM: [your estimate]
SIGMA: [your uncertainty]
"""

FLOAT_RE = re.compile(r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?")

PER_IMAGE_MAX_WORKERS = 6
MAX_RETRIES = 4
BACKOFF_BASE = 0.8
BACKOFF_JITTER = 0.25

# ---------- helpers ----------
def guess_mime(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext in (".jpg", ".jpeg"):
        return "image/jpeg"
    if ext == ".png":
        return "image/png"
    return "application/octet-stream"

def b64_image(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

def parse_first_float(text: str) -> Optional[float]:
    m = FLOAT_RE.search(text or "")
    if not m:
        return None
    try:
        return float(m.group(0))
    except ValueError:
        return None

def parse_json_reply(text: str) -> dict:
    """Return dict with keys: skip(bool), com(float|None), sigma(float|None), reason(str)."""
    text = (text or "").strip()
    def _default(reason="non_json_reply"):
        return {"skip": True, "com": None, "sigma": None, "reason": reason}

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        # Try to salvage a JSON block
        s, e = text.find("{"), text.rfind("}")
        if s >= 0 and e > s:
            try:
                data = json.loads(text[s:e+1])
            except Exception:
                return _default()
        else:
            return _default()

    com = data.get("com", None)
    sigma = data.get("sigma", None)
    reason = str(data.get("reason", ""))

    # Make sure numeric fields are numbers
    try:
        com = float(com) if com is not None else None
    except Exception:
        com = None
    try:
        sigma = float(sigma) if sigma is not None else None
    except Exception:
        sigma = None

    # Sanity checks
    if com is None or not (-1.0 <= com <= 1.0):
        # Not fatal—mark skip so caller can fall back if desired
        return {"skip": True, "com": None, "sigma": sigma, "reason": reason or "invalid_com"}
    if sigma is None or sigma < 0:
        sigma = None  # keep but don't skip if COM is valid

    return {"skip": False, "com": com, "sigma": sigma, "reason": reason}

def chat_once_with_retry(client: OpenAI, model: str, prompt: str, b64img: str, mime: str, run_id: int = 0) -> str:
    messages = [{
        "role": "user",
        "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64img}"}},
        ],
    }]
    last_err = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            # Clean API call without temperature/seed (they were making it MORE deterministic)
            resp = client.chat.completions.create(
                model=model, 
                messages=messages
            )
            return resp.choices[0].message.content or ""
        except RateLimitError as e:
            # If it's a hard quota error, don't spin.
            if "insufficient_quota" in str(e).lower():
                raise
            delay = (BACKOFF_BASE ** attempt) + random.uniform(0, BACKOFF_JITTER)
            print(f"[retry {attempt}/{MAX_RETRIES}] Rate limit: {e}. Sleeping {delay:.2f}s...")
            time.sleep(delay)
            last_err = e
        except APIStatusError as e:
            delay = (BACKOFF_BASE ** attempt) + random.uniform(0, BACKOFF_JITTER)
            print(f"[retry {attempt}/{MAX_RETRIES}] API status: {e}. Sleeping {delay:.2f}s...")
            time.sleep(delay)
            last_err = e
        except BadRequestError as e:
            raise e
    raise RuntimeError(f"Exceeded retries. Last error: {last_err}")

def do_one_call(client: OpenAI, model: str, prompt: str, b64img: str, mime: str, run_id: int):
    """Return a dict with run, raw, parsed_com, parsed_sigma, fallback_used(bool)."""
    # Add unique identifier to break potential caching
    prompt_with_id = prompt + f"\n\n[Analysis #{run_id}]"
    text = chat_once_with_retry(client, model, prompt_with_id, b64img, mime, run_id)
    # Parse COM and SIGMA from natural language response
    com = None
    sig = None
    fallback_used = False
    
    # Look for "COM: X" and "SIGMA: Y" patterns (more flexible matching)
    com_match = re.search(r"COM:\s*([-+]?\d*\.?\d+)", text, re.IGNORECASE)
    sigma_match = re.search(r"(?:SIGMA|uncertainty):\s*([-+]?\d*\.?\d+)", text, re.IGNORECASE)
    
    if com_match:
        com_val = float(com_match.group(1))
        # Clamp COM to valid range [-1, 1]
        if com_val < -1.0:
            print(f"[Warning] COM {com_val} < -1, clamping to -1")
            com = -1.0
        elif com_val > 1.0:
            print(f"[Warning] COM {com_val} > 1, clamping to 1") 
            com = 1.0
        else:
            com = com_val
    else:
        # Fallback: first float, then clamp
        com_val = parse_first_float(text)
        if com_val is not None:
            com = max(-1.0, min(1.0, com_val))
            if com != com_val:
                print(f"[Warning] Fallback COM {com_val} clamped to {com}")
            fallback_used = True
        
    if sigma_match:
        sig_val = float(sigma_match.group(1))
        # Validate sigma is non-negative
        if sig_val >= 0:
            sig = sig_val
        else:
            sig = None
    return {
        "run": run_id,
        "raw": text,
        "parsed_com": com,
        "parsed_sigma": sig,
        "reason": text,  # Full response is the reasoning
        "fallback_used": fallback_used
    }

def mean_std(vals: List[float]) -> Tuple[float, float]:
    n = len(vals)
    mu = sum(vals) / n
    if n > 1:
        var = sum((x - mu) ** 2 for x in vals) / (n - 1)
        sigma = math.sqrt(var)
    else:
        sigma = float("nan")
    return mu, sigma

# ---------- main per-image ----------
def process_image(client: OpenAI, image_path: str, model: str, N: int, prompt: str) -> dict:
    print(f"\n=== Processing {os.path.basename(image_path)} ===")
    b64img = b64_image(image_path)
    mime = guess_mime(image_path)

    com_samples: List[float] = []
    sigma_samples: List[float] = []
    results = []

    max_workers = min(PER_IMAGE_MAX_WORKERS, N)
    
    # Create vlm/outputs directory if it doesn't exist
    script_dir = os.path.dirname(os.path.abspath(__file__))
    outputs_dir = os.path.join(script_dir, "outputs")
    os.makedirs(outputs_dir, exist_ok=True)
    
    base_name = os.path.splitext(os.path.basename(image_path))[0]
    runs_path = os.path.join(outputs_dir, f"{base_name}.gpt_com_runs.jsonl")
    with open(runs_path, "w") as runs_file:
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futures = [ex.submit(do_one_call, client, model, prompt, b64img, mime, i + 1) for i in range(N)]
            for fut in as_completed(futures):
                try:
                    rec = fut.result()
                    print(f"\n--- Run {rec['run']} ---")
                    print(rec["raw"].strip())
                    if isinstance(rec["parsed_com"], (int, float)):
                        com_samples.append(float(rec["parsed_com"]))
                        print(f"[parsed COM ~ {rec['parsed_com']:.4f}]")
                    else:
                        print("[warning] Could not parse a numeric COM from the reply.")
                    if isinstance(rec["parsed_sigma"], (int, float)):
                        sigma_samples.append(float(rec["parsed_sigma"]))
                    runs_file.write(json.dumps(rec) + "\n")
                    results.append(rec)
                except (BadRequestError, RateLimitError, APIStatusError, RuntimeError) as e:
                    err_rec = {"run": None, "error": str(e)}
                    print(f"\n--- Run error ---\n{e}\n")
                    runs_file.write(json.dumps(err_rec) + "\n")
                    results.append(err_rec)

    ts = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime())
    valid = [v for v in com_samples if v is not None]

    if not valid:
        print(f"\nNo numeric COM values parsed for {image_path}.")
        report = {
            "timestamp": ts,
            "image": image_path,
            "model": model,
            "prompt": prompt,
            "N": N,
            "estimates_com": [],
            "estimates_sigma_reported": sigma_samples,
            "mean": None,
            "std": None,
            "runs_count": len(results),
            "error": "No valid COM values"
        }
    else:
        mu, sigma = mean_std(valid)
        
        # Calculate statistics for GPT's sigma estimates
        if sigma_samples:
            sigma_mean, sigma_std = mean_std(sigma_samples)
            print(f"[Debug] Sigma values: {sigma_samples} (count: {len(sigma_samples)})")
        else:
            sigma_mean, sigma_std = None, None
            print("[Debug] No sigma values found")
            
        print("\n================ SUMMARY ================")
        print(f"Image: {os.path.basename(image_path)}")
        print(f"Parsed {len(valid)}/{N} numeric COM values.")
        print(f"Mean COM:  {mu:.4f}")
        print(f"Std (σ):   {sigma:.4f}")
        if sigma_mean is not None:
            print(f"GPT Mean Uncertainty: {sigma_mean:.4f}")
            print(f"GPT Std Uncertainty:  {sigma_std:.4f}")
        print("=========================================")
        report = {
            "timestamp": ts,
            "image": image_path,
            "model": model,
            "prompt": prompt,
            "N": N,
            "estimates_com": valid,
            "estimates_sigma_reported": sigma_samples,
            "mean": mu,
            "std": sigma,
            "sigma_mean": sigma_mean,
            "sigma_std": sigma_std,
            "runs_count": len(results)
        }

    # Per-image report JSON
    report_path = os.path.join(outputs_dir, f"{base_name}.gpt_com_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved detailed report to: {report_path}")
    print(f"Saved per-run raw log to: {runs_path}")

    # Compact summary for directory-level aggregation
    return {
        "timestamp": ts,
        "image": image_path,
        "model": model,
        "N": N,
        "valid_count": len(valid),
        "mean": report.get("mean"),
        "std": report.get("std"),
        "sigma_mean": report.get("sigma_mean"),
        "sigma_std": report.get("sigma_std")
    }

def main():
    if len(sys.argv) < 2:
        print("Usage: python prompt_gpt_for_com_batch.py /path/to/image_directory [model] [N]")
        sys.exit(1)

    image_dir = sys.argv[1]
    model = sys.argv[2] if len(sys.argv) > 2 else "gpt-5"
    try:
        N = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    except ValueError:
        print("N must be an integer.")
        sys.exit(1)

    # API key
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        api_key = getpass("Enter OpenAI API key (input hidden): ").strip()
    client = OpenAI(api_key=api_key)

    # Collect images
    image_files = [os.path.join(image_dir, f) for f in os.listdir(image_dir)
                   if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    if not image_files:
        print(f"No images found in directory {image_dir}")
        sys.exit(1)

    print(f"Found {len(image_files)} images. Processing each with N={N} calls...\n")

    # Process each image
    all_results = []
    for img_path in sorted(image_files):
        result = process_image(client, img_path, model, N, PROMPT)
        all_results.append(result)

    # Create vlm/outputs directory for summary files
    script_dir = os.path.dirname(os.path.abspath(__file__))
    outputs_dir = os.path.join(script_dir, "outputs")
    os.makedirs(outputs_dir, exist_ok=True)

    # Save prompt to text file
    prompt_path = os.path.join(outputs_dir, "prompt_used.txt")
    with open(prompt_path, "w") as f:
        f.write(PROMPT)
    print(f"Saved prompt to: {prompt_path}")

    # Save directory summary JSON
    summary_path = os.path.join(outputs_dir, "gpt_com_summary.json")
    with open(summary_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved overall summary to: {summary_path}")

    # Save directory summary CSV (easy to inspect)
    csv_path = os.path.join(outputs_dir, "gpt_com_summary.csv")
    with open(csv_path, "w", newline="") as cf:
        writer = csv.writer(cf)
        writer.writerow(["timestamp", "image", "model", "N", "valid_count", "mean", "std", "sigma_mean", "sigma_std"])
        for r in all_results:
            writer.writerow([
                r.get("timestamp"), r.get("image"), r.get("model"),
                r.get("N"), r.get("valid_count"), r.get("mean"), r.get("std"),
                r.get("sigma_mean"), r.get("sigma_std")
            ])
    print(f"Saved CSV summary to: {csv_path}")
    
    # Generate aggregate analysis
    analyze_aggregate_results(csv_path, outputs_dir)

def analyze_aggregate_results(csv_path: str, outputs_dir: str):
    """Analyze aggregate statistics from individual JSON files"""
    import pandas as pd
    import json
    import glob
    
    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        print(f"Could not read CSV for analysis: {e}")
        return
    
    # Collect ALL individual estimates from JSON files
    all_com_estimates = []
    all_sigma_estimates = []
    
    json_files = glob.glob(os.path.join(outputs_dir, "*.gpt_com_report.json"))
    
    for json_file in json_files:
        try:
            with open(json_file, 'r') as f:
                data = json.load(f)
                if 'estimates_com' in data:
                    all_com_estimates.extend(data['estimates_com'])
                if 'estimates_sigma_reported' in data:
                    all_sigma_estimates.extend(data['estimates_sigma_reported'])
        except Exception as e:
            print(f"Error reading {json_file}: {e}")
    
    # Calculate aggregate statistics from ALL individual estimates
    if all_com_estimates:
        import numpy as np
        overall_mean_com = np.mean(all_com_estimates)
        overall_std_com = np.std(all_com_estimates, ddof=1)
        total_estimates = len(all_com_estimates)
    else:
        overall_mean_com = overall_std_com = total_estimates = 0
        
    if all_sigma_estimates:
        overall_mean_sigma = np.mean(all_sigma_estimates)
        overall_std_sigma = np.std(all_sigma_estimates, ddof=1)
        total_sigmas = len(all_sigma_estimates)
    else:
        overall_mean_sigma = overall_std_sigma = total_sigmas = 0
    
    # Combine aleatoric + epistemic uncertainty using variance addition
    if all_com_estimates and all_sigma_estimates:
        # Aleatoric uncertainty: mean of GPT's reported sigmas
        sigma_aleatoric = overall_mean_sigma
        # Epistemic uncertainty: std of COM predictions across queries
        sigma_epistemic = overall_std_com
        # Total uncertainty: add variances, then sqrt
        total_var = sigma_aleatoric**2 + sigma_epistemic**2
        sigma_total = np.sqrt(total_var)
    else:
        sigma_aleatoric = overall_mean_sigma if all_sigma_estimates else None
        sigma_epistemic = overall_std_com if all_com_estimates else None
        sigma_total = None
    
    # Per-image statistics (for comparison)
    per_image_mean_com = df['mean'].mean()
    std_of_image_means = df['mean'].std()
    average_within_image_std = df['std'].mean()
    
    # Create analysis report
    report = f"""GPT CENTER OF MASS ESTIMATION - AGGREGATE ANALYSIS
================================================

EXPERIMENT SETUP:
- Model: {df['model'].iloc[0] if len(df) > 0 else 'unknown'}
- Total Images: {len(df)}
- Queries per Image: {df['N'].iloc[0] if len(df) > 0 else 'unknown'}
- Total Individual Estimates: {total_estimates}
- Total Sigma Estimates: {total_sigmas}

INDIVIDUAL IMAGE RESULTS:
"""
    
    for i, row in df.iterrows():
        report += f"- {os.path.basename(row['image'])}: COM = {row['mean']:.3f} ± {row['std']:.3f}\n"
    
    # Format uncertainty values separately to avoid f-string issues
    aleatoric_str = f"{sigma_aleatoric:.3f}" if sigma_aleatoric is not None else "N/A"
    epistemic_str = f"{sigma_epistemic:.3f}" if sigma_epistemic is not None else "N/A"
    total_str = f"{sigma_total:.3f}" if sigma_total is not None else "N/A"
    
    report += f"""
AGGREGATE STATISTICS (ALL INDIVIDUAL ESTIMATES):
- Overall Mean COM: {overall_mean_com:.3f}
- Overall Std COM: {overall_std_com:.3f}
- Overall Mean Sigma: {overall_mean_sigma:.3f}
- Overall Std Sigma: {overall_std_sigma:.3f}

UNCERTAINTY DECOMPOSITION:
- Aleatoric Uncertainty (σ_aleatoric): {aleatoric_str}
- Epistemic Uncertainty (σ_epistemic): {epistemic_str}  
- Total Combined Uncertainty (σ_total): {total_str}

PER-IMAGE STATISTICS (FOR COMPARISON):
- Mean of image means: {per_image_mean_com:.3f}
- Std of image means: {std_of_image_means:.3f}
- Average within-image std: {average_within_image_std:.3f}

INTERPRETATION:
- True aggregate COM = {overall_mean_com:.3f} ± {overall_std_com:.3f}
- GPT reports uncertainty = {overall_mean_sigma:.3f} ± {overall_std_sigma:.3f}
- GPT uncertainty {'well-calibrated' if abs(overall_std_com - overall_mean_sigma) < 0.05 else 'not well-calibrated'} 
  (actual std {overall_std_com:.3f} vs reported {overall_mean_sigma:.3f})

SUMMARY STATISTICS:
- Aggregate Mean: {overall_mean_com:.4f}
- Aggregate Std: {overall_std_com:.4f} 
- GPT Mean Uncertainty: {overall_mean_sigma:.4f}
- GPT Uncertainty Std: {overall_std_sigma:.4f}
"""
    
    # Save analysis
    analysis_path = os.path.join(outputs_dir, "aggregate_analysis.txt")
    with open(analysis_path, 'w') as f:
        f.write(report)
    
    print(f"Saved aggregate analysis to: {analysis_path}")
    print("\n" + "="*50)
    print("QUICK SUMMARY (ALL INDIVIDUAL ESTIMATES):")
    print(f"Aggregate Mean COM: {overall_mean_com:.3f}")
    print(f"Aggregate Std COM: {overall_std_com:.3f}")
    print(f"GPT Mean Uncertainty: {overall_mean_sigma:.3f}")
    print(f"GPT Std Uncertainty: {overall_std_sigma:.3f}")
    print(f"Total Estimates: {total_estimates}")
    print("\nUNCERTAINTY DECOMPOSITION:")
    print(f"Aleatoric Uncertainty: {aleatoric_str}")
    print(f"Epistemic Uncertainty: {epistemic_str}")
    print(f"Total Combined Uncertainty: {total_str}")
    print("="*50)

if __name__ == "__main__":
    main()