#!/usr/bin/env python3
"""
================================================================================
KAVACH-LM Interactive Local Chat & Fraud Classification Demo
================================================================================

SETUP:
1. Install dependencies from requirements.txt:
       pip install -r requirements.txt

2. Run the demo:
       python kavach_chat_demo.py

3. Select your model folder in the popup Explorer window:
   - Supports standalone fused models (`config.json` + `*.safetensors`)
   - Supports LoRA adapters (`adapter_config.json` + `adapter_model.safetensors`)
================================================================================
"""

import os
import sys
import re
import json
import glob
import subprocess

# ------------------------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "You are KAVACH-LM, an Indian cyber-fraud detection assistant. "
    "Analyze messages carefully and distinguish genuine, suspicious "
    "and scam messages. Do not assume that every message mentioning "
    "money, OTP, banking or courier services is fraudulent."
)


# ------------------------------------------------------------------------------
# 2. MODEL FOLDER VALIDATION & NATIVE OS FOLDER PICKER DIALOG
# ------------------------------------------------------------------------------
def detect_model_type(folder_path: str) -> str | None:
    """
    Returns:
      - 'fused' if folder has config.json + *.safetensors (or *.bin)
      - 'lora'  if folder has adapter_config.json + adapter_model.*
      - None    otherwise
    """
    if not folder_path or not os.path.isdir(folder_path):
        return None

    has_adapter_cfg = os.path.isfile(os.path.join(folder_path, "adapter_config.json"))
    has_adapter_wt = (
        os.path.isfile(os.path.join(folder_path, "adapter_model.safetensors"))
        or os.path.isfile(os.path.join(folder_path, "adapter_model.bin"))
    )
    if has_adapter_cfg and has_adapter_wt:
        return "lora"

    has_cfg = os.path.isfile(os.path.join(folder_path, "config.json"))
    has_weights = (
        len(glob.glob(os.path.join(folder_path, "*.safetensors"))) > 0
        or len(glob.glob(os.path.join(folder_path, "*.bin"))) > 0
    )
    if has_cfg and has_weights:
        return "fused"

    return None


def resolve_selected_folder(selected_path: str) -> tuple[str, str] | None:
    """
    Checks the clicked folder directly, or 1 level inside it (in case the user
    clicked an outer extracted ZIP folder containing the inner model subfolder).
    Returns (resolved_folder_path, model_type) or None.
    """
    abs_p = os.path.abspath(os.path.expanduser(selected_path))
    mtype = detect_model_type(abs_p)
    if mtype:
        return abs_p, mtype

    if os.path.isdir(abs_p):
        try:
            matches = []
            for entry in sorted(os.listdir(abs_p)):
                sub = os.path.join(abs_p, entry)
                sub_type = detect_model_type(sub)
                if sub_type:
                    matches.append((sub, sub_type))
            if len(matches) == 1:
                return matches[0]
        except PermissionError:
            pass
    return None


def get_initial_picker_dir() -> str:
    """Starts the folder picker in the parent folder (e.g. C:\\ADAPTION_LABS) if inside GITHUB."""
    cwd = os.getcwd()
    if os.path.basename(cwd).lower() in {"github", "scripts", "src", "code"}:
        parent = os.path.dirname(cwd)
        if os.path.isdir(parent):
            return parent
    return cwd


def open_native_folder_picker(initial_dir: str) -> str | None:
    """Open a native folder picker, with a Tkinter fallback.

    Windows uses .NET FolderBrowserDialog first. This avoids common hidden
    Tk-root/focus problems and does not require Tk support in Python.
    """
    initial_dir = os.path.abspath(os.path.expanduser(initial_dir or os.getcwd()))
    if not os.path.isdir(initial_dir):
        initial_dir = os.path.expanduser("~")

    if os.name == "nt":
        # Pass the path through the environment, not interpolated PowerShell code.
        ps_script = r'''Add-Type -AssemblyName System.Windows.Forms
$dialog = New-Object System.Windows.Forms.FolderBrowserDialog
$dialog.Description = 'Select KAVACH-LM Model Folder (Fused Model or LoRA Adapter)'
$dialog.ShowNewFolderButton = $false
$start = $env:KAVACH_PICKER_INITIAL_DIR
if ([System.IO.Directory]::Exists($start)) { $dialog.SelectedPath = $start }
$result = $dialog.ShowDialog()
if ($result -eq [System.Windows.Forms.DialogResult]::OK) {
    [Console]::Out.WriteLine($dialog.SelectedPath)
    exit 0
}
exit 2
'''
        env = os.environ.copy()
        env["KAVACH_PICKER_INITIAL_DIR"] = initial_dir
        commands = [
            ["powershell.exe", "-NoLogo", "-NoProfile", "-STA", "-WindowStyle", "Hidden", "-Command", ps_script],
            ["pwsh.exe", "-NoLogo", "-NoProfile", "-STA", "-Command", ps_script],
        ]
        for command in commands:
            try:
                completed = subprocess.run(
                    command, capture_output=True, text=True, encoding="utf-8",
                    errors="replace", timeout=300, env=env, check=False,
                )
                if completed.returncode == 0:
                    lines = completed.stdout.strip().splitlines()
                    selected = lines[-1].strip() if lines else ""
                    if selected and os.path.isdir(selected):
                        return selected
                    raise RuntimeError("Windows folder picker returned an invalid path.")
                if completed.returncode == 2:
                    return None
                # If Windows PowerShell fails, try PowerShell 7, then Tkinter.
            except FileNotFoundError:
                continue
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError("Windows folder picker timed out.") from exc

    # Cross-platform fallback, or Windows fallback if PowerShell is unavailable.
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    try:
        root.withdraw()
        root.update_idletasks()
        try:
            root.attributes("-topmost", True)
            root.lift()
            root.focus_force()
        except tk.TclError:
            pass
        root.update()
        chosen = filedialog.askdirectory(
            parent=root,
            initialdir=initial_dir,
            title="Select KAVACH-LM Model Folder (Fused Model or LoRA Adapter)",
            mustexist=True,
        )
        return chosen if chosen and os.path.isdir(chosen) else None
    finally:
        try:
            root.destroy()
        except tk.TclError:
            pass


def select_model_folder() -> tuple[str, str]:
    """Opens the graphical folder picker directly (zero typing) and validates selection."""
    start_dir = get_initial_picker_dir()
    print("=" * 72)
    print("  KAVACH-LM MODEL FOLDER PICKER")
    print("=" * 72)
    print("  Opening Folder Picker window...")
    print("  -> Browse to your fused model folder (e.g., FINAL / merged_qwen35_4b_v2)")
    print("     or LoRA adapter folder, then click 'Select Folder'.")
    print("=" * 72)

    while True:
        try:
            picked = open_native_folder_picker(start_dir)
        except Exception as e:
            raise RuntimeError(
                "Could not open the graphical folder picker. Confirm Windows "
                "PowerShell or Tkinter is available. Original error: "
                f"{type(e).__name__}: {e}"
            ) from e

        if not picked:
            print("[!] Folder selection cancelled. Exiting.")
            sys.exit(0)

        resolved = resolve_selected_folder(picked)
        if resolved:
            folder_path, model_type = resolved
            st_files = glob.glob(os.path.join(folder_path, "*.safetensors"))
            size_gb = sum(os.path.getsize(f) for f in st_files) / (1024 ** 3)
            label = "Standalone Fused Model" if model_type == "fused" else "LoRA Adapter"
            print(f"\nSelected [{label}]: {folder_path} ({size_gb:.2f} GB)")
            return folder_path, model_type

        print(
            f"\n[!] '{picked}' does not contain `config.json` + `*.safetensors` "
            f"(or `adapter_config.json`).\n"
            f"    Please select the exact folder containing the `.safetensors` files."
        )
        start_dir = picked


# ------------------------------------------------------------------------------
# 3. LOAD FUSED MODEL OR LORA ADAPTER + BASE MODEL
# ------------------------------------------------------------------------------
def _load_hf_model(model_id_or_dir: str, dtype, device_map):
    from transformers import AutoModelForImageTextToText, AutoModelForCausalLM

    try:
        return AutoModelForImageTextToText.from_pretrained(
            model_id_or_dir,
            dtype=dtype,
            device_map=device_map,
            low_cpu_mem_usage=True,
            trust_remote_code=True
        )
    except Exception:
        return AutoModelForCausalLM.from_pretrained(
            model_id_or_dir,
            dtype=dtype,
            device_map=device_map,
            low_cpu_mem_usage=True,
            trust_remote_code=True
        )


def load_kavach_model(model_dir: str, model_type: str):
    """Loads either a standalone fused model or base model + LoRA adapter."""
    # Heavy ML dependencies load only after the folder picker has completed.
    import torch
    from transformers import AutoTokenizer

    has_gpu = torch.cuda.is_available()
    dtype = torch.float16 if has_gpu else torch.float32
    device_map = "auto" if has_gpu else None

    print(
        f"Hardware detected: {'CUDA GPU (' + torch.cuda.get_device_name(0) + ')' if has_gpu else 'CPU'} "
        f"| Precision: {dtype}"
    )

    if model_type == "fused":
        print(f"Loading standalone fused model from:\n  {model_dir}")
        tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
        model = _load_hf_model(model_dir, dtype=dtype, device_map=device_map)
    else:
        from peft import PeftModel
        with open(os.path.join(model_dir, "adapter_config.json"), encoding="utf-8") as f:
            adapter_cfg = json.load(f)
        base_model_id = adapter_cfg.get("base_model_name_or_path", "Qwen/Qwen3.5-4B")
        print(f"LoRA adapter detected! Loading base model '{base_model_id}' and attaching adapter...")
        tokenizer = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=True)
        base_model = _load_hf_model(base_model_id, dtype=dtype, device_map=device_map)
        peft_model = PeftModel.from_pretrained(base_model, model_dir, is_trainable=False)
        model = peft_model.merge_and_unload()

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    if not has_gpu:
        model = model.to("cpu")
    model.eval()
    print("Model loaded and ready!\n")
    return model, tokenizer


# ------------------------------------------------------------------------------
# 4. INFERENCE & OUTPUT PARSING (Verdict + Risk Rate %)
# ------------------------------------------------------------------------------
def _normalize_verdict(raw_val: str) -> str:
    val = str(raw_val).strip().lower()
    if any(k in val for k in ["scam", "fraud", "high_risk", "high risk", "phishing", "malicious"]):
        return "SCAM"
    if any(k in val for k in ["suspicious", "medium", "caution", "warning", "unverified"]):
        return "SUSPICIOUS"
    if any(k in val for k in ["legitimate", "looks genuine", "genuine", "safe", "low_risk", "low risk", "benign"]):
        return "LEGITIMATE"
    return "UNKNOWN"


def parse_model_output(raw_text: str) -> dict:
    """Extracts structured verdict, risk rate %, and explanation from model response."""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text.strip(), flags=re.IGNORECASE).strip()

    verdict = "UNKNOWN"
    rate_str = "N/A"
    reason = ""

    # 1. Try JSON parsing first
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            for k in ["verdict", "classification", "category", "label", "assessment", "status"]:
                if k in obj and obj[k]:
                    verdict = _normalize_verdict(obj[k])
                    break
            for k in ["risk_score", "confidence_score", "confidence", "score", "rate"]:
                if k in obj and obj[k] is not None:
                    num = float(str(obj[k]).replace("%", "").strip())
                    rate_str = f"{int(round(num))}%" if num.is_integer() else f"{num:.1f}%"
                    break
            for k in ["reason", "explanation", "analysis", "summary", "reasoning"]:
                if k in obj and obj[k]:
                    reason = str(obj[k]).strip()
                    break
    except (ValueError, TypeError):
        pass

    # 2. Regex fallback if response is partially formatted or plain text
    if verdict == "UNKNOWN":
        m_v = re.search(
            r'(?i)["\']?(?:verdict|classification|category|label|assessment|status)["\']?\s*[:=]\s*["\']?([^"\'\n,}]+)',
            cleaned
        )
        if m_v:
            verdict = _normalize_verdict(m_v.group(1))
        else:
            verdict = _normalize_verdict(cleaned)

    if rate_str == "N/A":
        m_r = re.search(
            r'(?i)["\']?(?:risk_score|confidence_score|confidence|score|rate)["\']?\s*[:=]\s*["\']?(\d+(?:\.\d+)?)\s*%?',
            cleaned
        )
        if m_r:
            num = float(m_r.group(1))
            rate_str = f"{int(round(num))}%" if num.is_integer() else f"{num:.1f}%"

    return {
        "verdict": verdict,
        "rate": rate_str,
        "reason": reason,
        "raw": cleaned
    }


def classify_message(model, tokenizer, message_text: str) -> dict:
    """Runs KAVACH-LM inference on a single user-entered SMS/message."""
    import torch

    chat = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": message_text.strip()}
    ]

    try:
        prompt_str = tokenizer.apply_chat_template(
            chat,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )
    except TypeError:
        prompt_str = tokenizer.apply_chat_template(
            chat,
            tokenize=False,
            add_generation_prompt=True
        )

    inputs = tokenizer(prompt_str, return_tensors="pt").to(model.device)
    prompt_len = inputs["input_ids"].shape[1]

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id
        )

    raw_response = tokenizer.decode(outputs[0][prompt_len:], skip_special_tokens=True).strip()
    return parse_model_output(raw_response)


# ------------------------------------------------------------------------------
# 5. INTERACTIVE CHAT LOOP
# ------------------------------------------------------------------------------
def main():
    # Open the picker before importing torch/transformers.
    model_dir, model_type = select_model_folder()
    model, tokenizer = load_kavach_model(model_dir, model_type)

    print("=" * 72)
    print("  KAVACH-LM CYBER-FRAUD DETECTOR — INTERACTIVE CHAT DEMO")
    print("=" * 72)
    print("  Paste or type any SMS / WhatsApp / Email message and press ENTER.")
    print("  Commands: 'switch' to pick another folder | 'exit' to quit")
    print("=" * 72)

    while True:
        try:
            user_msg = input("\nEnter message > ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting KAVACH-LM demo.")
            break

        if not user_msg:
            continue
        if user_msg.lower() in {"exit", "quit", "q"}:
            print("Goodbye!")
            break
        if user_msg.lower() == "switch":
            del model, tokenizer
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            model_dir, model_type = select_model_folder()
            model, tokenizer = load_kavach_model(model_dir, model_type)
            continue

        print("Analyzing message...")
        result = classify_message(model, tokenizer, user_msg)

        print("-" * 72)
        print(f"  CLASSIFICATION : {result['verdict']}")
        print(f"  RISK RATE      : {result['rate']}")
        if result["reason"]:
            print(f"  REASON         : {result['reason']}")
        print("-" * 72)
        print("  RAW MODEL OUTPUT:")
        print(f"  {result['raw']}")
        print("-" * 72)


if __name__ == "__main__":
    main()