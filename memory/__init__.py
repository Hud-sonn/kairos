"""Memory package — session, persistent, Obsidian, and codebase-graph memory.

Usage:
    injector = MemoryInjector(
        session=SessionMemory(max_size=50),
        persistent=PersistentMemory("path/to/db.sqlite"),
        obsidian=ObsidianWriter("/path/to/obsidian/vault"),
    )
    messages = injector.build_messages("user input", system_prompt)
    response = brain.chat(messages)
    injector.record_interaction("user input", response, summary="...")
"""

from memory.session import SessionMemory, Message
from memory.persistent import PersistentMemory
from memory.obsidian import ObsidianWriter
from memory.graphify import GraphifyBridge
from memory.injector import MemoryInjector

__all__ = [
    "SessionMemory",
    "Message",
    "PersistentMemory",
    "ObsidianWriter",
    "GraphifyBridge",
    "MemoryInjector",
]
