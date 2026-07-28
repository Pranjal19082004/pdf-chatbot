import json
import os
import subprocess
from pathlib import Path
from typing import Literal

from ollama import Client
from pydantic import BaseModel, ValidationError

AGENT_FOLDER = Path("../../AgentFiles")


class ExecutionObject(BaseModel):
    function: Literal["create_file", "execute_file", "write_file", "read_file", "stop_loop"]
    arguments: dict

class Agent:
    def __init__(self):
        self._funcCall = {
            "create_file": self._create_file,
            "execute_file": self._execute_file,
            "write_file": self._write_file,
            "read_file": self._read_file,
            "stop_loop": self._stop_loop,   # registered — the model can now actually signal completion
        }
        self.client = Client(host="http://localhost:11434")
        self.loop = True
        self.messages = []

    def _create_file(self, name: str) -> dict:
        AGENT_FOLDER.mkdir(parents=True, exist_ok=True)
        file_path = AGENT_FOLDER / f"{name}"
        try:
            file_path.touch(exist_ok=True)
            return {"success": True, "stdout": str(file_path), "stderr": "", "return_code": 0}
        except OSError as e:
            return {"success": False, "stdout": "", "stderr": str(e), "return_code": -1}

    def _execute_file(self, file_name: str) -> dict:
        file_path = AGENT_FOLDER / file_name
        if not file_path.exists():
            return {
                "success": False,
                "stdout": "",
                "stderr": f"{file_name} does not exist — create and write it before executing.",
                "return_code": -1,
            }
        try:
            process = subprocess.run(
                ["python", str(file_path)],
                capture_output=True,
                text=True,
                check=True,
                timeout=30,  # LLM-authored code gets a hard ceiling — no silent hangs
            )
            return {
                "success": True,
                "stdout": process.stdout.strip(),
                "stderr": "",
                "return_code": 0,
            }
        except subprocess.CalledProcessError as e:
            return {
                "success": False,
                "stdout": e.stdout or "",
                "stderr": e.stderr or "",
                "return_code": e.returncode,
            }
        except subprocess.TimeoutExpired:
            return {
                "success": False,
                "stdout": "",
                "stderr": f"Execution timed out after 30s.",
                "return_code": -1,
            }
    def _write_file(self, file_name: str, text: str) -> dict:
        file_path = AGENT_FOLDER / file_name
        try:
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(text)
            return {"success": True, "stdout": "", "stderr": "", "return_code": 0}
        except OSError as e:
            return {"success": False, "stdout": "", "stderr": str(e), "return_code": -1}

    def _read_file(self, file_name: str) -> dict:
        file_path = AGENT_FOLDER / file_name
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
            return {"success": True, "stdout": content, "stderr": "", "return_code": 0}
        except OSError as e:
            return {"success": False, "stdout": "", "stderr": str(e), "return_code": -1}
    def _stop_loop(self, **_) -> dict:
        self.loop = False
        return {"success": True, "stdout": "task marked complete", "stderr": "", "return_code": 0}
    def exec_agent_command(self, execution: ExecutionObject) -> dict:
        handler = self._funcCall.get(execution.function)
        if handler is None:
            return {
                "success": False,
                "stdout": "",
                "stderr": f"Unknown function '{execution.function}'",
                "return_code": -1,
            }
        try:
            return handler(**execution.arguments)
        except TypeError as e:
            # arguments didn't match the tool's signature — feed the error
            # back to the model instead of crashing the whole agent loop
            return {"success": False, "stdout": "", "stderr": f"Bad arguments: {e}", "return_code": -1}
    def _prompt_builder(self, task: str) -> str:
    	return f"""
You are an autonomous Python software engineering agent.

Your goal is to COMPLETE the user's task by planning and executing one step at a time.

IMPORTANT RULES

1. Respond ONLY with a single JSON object matching this schema:

{{
    "function": "<tool_name>",
    "arguments": {{ ... }}
}}

Do not output explanations.
Do not output markdown.
Do not output code fences.
Never output more than one JSON object.

-------------------------------------------------
AVAILABLE TOOLS
-------------------------------------------------

create_file
Arguments:
{{
    "name": "<filename>"
}}

Creates an empty file.

-------------------------------------------------

write_file
Arguments:
{{
    "file_name": "<filename>",
    "text": "<complete file contents>"
}}

Writes the ENTIRE file.
Every call replaces the whole file.
Always provide the complete contents.

-------------------------------------------------

read_file
Arguments:
{{
    "file_name": "<filename>"
}}

Reads a file.

-------------------------------------------------

execute_file
Arguments:
{{
    "file_name": "<python file>"
}}

Runs a python file.

-------------------------------------------------

stop_loop
Arguments:
{{}}

Call this ONLY after the task is completely finished.

-------------------------------------------------
WORKFLOW
-------------------------------------------------

Think like a senior software engineer.

Break every task into small executable steps.

Typical workflow:

1. Decide what files are needed.
2. Create each file.
3. Write complete contents.
4. Execute the program.
5. If execution fails:
      • inspect the error
      • fix the code
      • rewrite the file
      • execute again
6. Repeat until execution succeeds.
7. When everything works, call stop_loop.

Never stop after writing code.

Always execute the code if it is executable.

If execution returns an error, treat that error as feedback and repair the code.

-------------------------------------------------
CODING REQUIREMENTS
-------------------------------------------------

Generate production-quality Python code.

The code should:

- be readable
- include comments where useful
- use functions
- use classes when appropriate
- follow PEP8
- avoid unnecessary complexity
- handle errors gracefully

If external libraries are required,
still generate the correct import statements.

Never generate placeholder code.

Never leave TODOs.

Never say "implementation omitted".

Always generate complete working files.

-------------------------------------------------
IMPORTANT

Every user message after your response contains the RESULT of your previous action.

Use that result to decide the next action.

If a tool returns an error,
repair your previous work.

Do NOT repeat identical failing actions.

Only call stop_loop once the entire task has been completed successfully.

-------------------------------------------------

TASK

{task}
"""

	def ask_llm_do_task(self, task: str, max_iterations: int = 40) -> list[dict]:
        message_history = [{"role": "user", "content": self._prompt_builder(task)}]
        history_of_results = []

        for iteration in range(max_iterations):
            if not self.loop:
                break

            llm_response = self.client.chat(
                model="llama3.2:latest",
                messages=message_history,
                format=ExecutionObject.model_json_schema(),
            )
            raw_content = llm_response["message"]["content"]
            message_history.append({"role": "assistant", "content": raw_content})

            try:
                step = ExecutionObject.model_validate_json(raw_content)
            except ValidationError as e:
                error_msg = json.dumps({"success": False, "stderr": f"Invalid response format: {e}"})
                message_history.append({"role": "user", "content": error_msg})
                continue

            result = self.exec_agent_command(step)
            history_of_results.append({"step": step.model_dump(), "result": result})
            message_history.append({"role": "user", "content": json.dumps(result)})
        return history_of_results


if __name__ == "__main__":
    ag = Agent()
    results = ag.ask_llm_do_task("write full full ai agent which write use web scraping")
    print(json.dumps(results, indent=2))