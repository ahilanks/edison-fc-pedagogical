#!/usr/bin/env python3
import os
import sys
import logging
import argparse
from dotenv import load_dotenv

# Import your utilities + agent
from utils import (
    ocr_process_input,
    process_conversation_search,
)
from fc.fc_agent import ToolCallingAgent

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("app2")

# ---- course config loader ----
def load_course_config(course: str):
    """
    Load the prompts module for the given course and the .env file.
    Assumes ALL env is in a single .env at the repo root.
    """
    global prompts
    # Load single .env (not per-course)
    load_dotenv(".env", override=True)

    # Map the course name to a prompts module
    if "ds100" in course:
        import prompts.ds100_multiturn_prompts as prompts  # type: ignore
        return "ds100"
    elif "ds8" in course:
        import prompts.ds8_multiturn_prompts as prompts  # type: ignore
        return "ds8"
    elif "cs61a" in course:
        import prompts.cs61a_multiturn_prompts as prompts  # type: ignore
        return "cs61a"
    else:
        raise ValueError(f"Unsupported course: {course}")

# ---- REPL loop ----
def run_repl(course: str, model: str = "gpt-4o", seed: int = 42):
    canonical_course = load_course_config(course)
    logger.info("Loaded course config for %s", canonical_course)

    # Conversation history with restricted roles
    # Each turn is: {"role": "student" | "edison", "text": "..."}
    history = []

    # Prepare the agent
    agent = ToolCallingAgent(course=canonical_course, model=model, seed=seed)

    print(f"\n[edison:{canonical_course}] Terminal chatbot ready.")
    print("Type your message and press Enter. Use Ctrl-D (or Ctrl-C) to exit.\n")

    while True:
        try:
            user_text = input("student> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if not user_text:
            continue
        if user_text.lower() in {"exit", "quit"}:
            print("Goodbye.")
            break

        # Append the student's turn
        history.append({"role": "student", "text": user_text})

        try:
            # 1) OCR / cleaning
            processed_conversation = ocr_process_input(
                metadata=f"course: {canonical_course}",
                conversation_history=history
            )

            # 2) Summarize for search (agent uses this query)
            #    NOTE: File A pattern: pass conversation up to (but not including) the last turn
            summarize_prompt = prompts.get_summarize_conversation_prompt(
                processed_conversation[:-1]
            )
            processed_conversation_search = process_conversation_search(
                processed_conversation=processed_conversation,
                prompt_summarize=summarize_prompt
            )

            # 3) Agent call
            output = agent.process_query(query=processed_conversation_search)

            # 4) Extract response (fallback if missing)
            response = output.get("response", "").strip()
            if not response:
                response = "(No response from agent.)"

        except Exception as e:
            logger.exception("Error while processing query: %s", e)
            response = f"(Error: {e})"

        # Append edison’s turn and print
        history.append({"role": "edison", "text": response})
        print(f"edison> {response}\n")

def main():
    parser = argparse.ArgumentParser(description="Terminal Edison chatbot (agent-based).")
    parser.add_argument("--course", required=True, help="Course key (e.g., ds100, ds8, cs61a)")
    parser.add_argument("--model", default="gpt-4o", help="LLM model id for the ToolCallingAgent")
    parser.add_argument("--seed", type=int, default=42, help="Seed for deterministic behavior where applicable")
    args = parser.parse_args()

    try:
        run_repl(course=args.course, model=args.model, seed=args.seed)
    except Exception as e:
        logger.exception("Fatal error: %s", e)
        sys.exit(1)

if __name__ == "__main__":
    main()
