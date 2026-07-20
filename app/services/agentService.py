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
        file_path = AGENT_FOLDER / f"{name}{extension}"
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
        prompt = """You are an agent that breaks a task into execution steps.

Respond with ONE execution object per turn: {"function": ..., "arguments": {...}}.
You will be told the result of each step before deciding the next one.

Available functions:
- create_file: creates an empty file. arguments: {"name": str, "extension": str (optional, default ".py")}
- write_file: writes text into an existing file. arguments: {"file_name": str, "text": str}
- execute_file: runs a python file that already exists. arguments: {"file_name": str}
- read_file: reads a file's contents. arguments: {"file_name": str}
- stop_loop: call this once the task is fully complete. arguments: {}

Assume no files exist yet — create before writing, write before executing.
If you need to inspect a result, write it to a file and read it back.
Call stop_loop as soon as the task is done — do not keep going after that.

Task:
"""
        return prompt + task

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
    results = ag.ask_llm_do_task("make a fastapi project that returns ok on '/'")
    print(json.dumps(results, indent=2))