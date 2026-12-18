import os
from datetime import datetime

from pydantic_ai import Agent
from pydantic_ai.models.ollama import OllamaModel
from pydantic_ai.providers.ollama import OllamaProvider

MODEL = OllamaModel(
    "qwen3.5:2b",
    provider=OllamaProvider(base_url="http://localhost:11434/v1")
)

def save_note(note: str) -> str:
    """save a note to a file with a timestamp"""
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    with open(f"note_{timestamp}.txt", "w") as f:
        f.write(note)
    return f"Note saved to note_{timestamp}.txt"

def read_note() -> str:
    """read back all previously saved notes"""
    notes = [
        f for f in os.listdir(".")
        if f.startswith("note_") and f.endswith(".txt")
    ]

    if not notes:
        return "No notes found."

    contents = []
    for filename in notes:
        with open(filename, "r", encoding="utf-8") as f:
            contents.append(f"{filename}:\n{f.read()}")

    return "\n\n".join(contents)

AGENT = Agent(
    model=MODEL,
    tools=[save_note, read_note],
    instructions=(
        "You are a helful assistant running 100% locally"
        "use your tools whenever they can help answer questions"
        "keep your tone short and friendly"
)
)

def main():
    history = []
    print("Welcome to the local assistant. Type 'exit' to quit.")
    while True:
        user_input = input("You: ")
        if user_input.lower() == "exit":
            break
        response = AGENT.run_sync(user_input, message_history=history)
        history = response.all_messages()
        print(f"Assistant: {response}")



if __name__ == "__main__":
    main()    
    