import uuid
from dotenv import load_dotenv

from livekit import agents
from livekit.agents import AgentSession, Agent, RoomInputOptions
from livekit.plugins import (
    openai,
    noise_cancellation,
    silero,
)
from livekit.plugins.turn_detector.multilingual import MultilingualModel
from adapters.langgraph import LLMAdapter
from langgraph.prebuilt import create_react_agent

load_dotenv(".env")


class Assistant(Agent):
    def __init__(self) -> None:
        super().__init__(instructions="You are a helpful voice AI assistant.")


async def entrypoint(ctx: agents.JobContext):
    graph = create_react_agent(
        model="openai:gpt-4o-mini",
        prompt="Use the tools to assist the user. If you don't know the answer, just say you don't know. Never make up an answer.",
        tools=[],
    )
    thread_id = uuid.uuid4().hex
    session = AgentSession(
        stt=openai.STT(),
        # llm=openai.LLM(model="gpt-4o-mini"),
        llm=LLMAdapter(
            graph=graph,
            config={"configuration": {"thread_id": thread_id}},
            subgraphs=True,
        ),
        tts=openai.TTS(),
        vad=silero.VAD.load(),
        turn_detection=MultilingualModel(),
    )

    await session.start(
        room=ctx.room,
        agent=Assistant(),
        room_input_options=RoomInputOptions(
            # For telephony applications, use `BVCTelephony` instead for best results
            noise_cancellation=noise_cancellation.BVC(),
        ),
    )

    await session.generate_reply(
        instructions="Greet the user and offer your assistance."
    )


if __name__ == "__main__":
    agents.cli.run_app(agents.WorkerOptions(entrypoint_fnc=entrypoint))
