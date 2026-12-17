"""Vespera, a local personal voice agent: Parakeet (STT) -> Gemma 4 E2B via llama.cpp (LLM) -> Kokoro-82M (TTS), over WebRTC.

Run:  ./run.sh      then open http://localhost:7860/client
"""
import asyncio

from loguru import logger

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import LLMRunFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair, LLMUserAggregatorParams
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.transports.base_transport import TransportParams

import memory
from bot_prompt import SYSTEM
from services import KokoroMLXTTSService, ParakeetSTTService, load_kokoro, load_parakeet

LLAMA_URL = "http://127.0.0.1:8081/v1"  # llama-server running Gemma 4 E2B
transport_params = {
    "webrtc": lambda: TransportParams(audio_in_enabled=True, audio_out_enabled=True),
}

# Load the heavy models once at startup. Pipecat services are single-use, so each call gets
# fresh service objects (cheap) that share these loaded models.
load_parakeet()
load_kokoro()

GREETING_REQUEST = "Say hello in one short, friendly sentence."


async def bot(runner_args: RunnerArguments):
    transport = await create_transport(runner_args, transport_params)
    stt = ParakeetSTTService()
    tts = KokoroMLXTTSService(voice="af_heart")

    llm = OpenAILLMService(
        api_key="not-needed",
        base_url=LLAMA_URL,
        settings=OpenAILLMService.Settings(model="gemma-4-e2b", max_tokens=200, temperature=0.3),
    )

    context = LLMContext(
        [{"role": "system", "content": SYSTEM + "\n\n" + memory.prompt_block()}],
        tools=memory.TOOLS,
    )
    user_agg, assistant_agg = LLMContextAggregatorPair(
        context, user_params=LLMUserAggregatorParams(vad_analyzer=SileroVADAnalyzer())
    )

    pipeline = Pipeline([
        transport.input(),
        stt,
        user_agg,
        llm,
        tts,
        transport.output(),
        assistant_agg,
    ])
    task = PipelineTask(pipeline, params=PipelineParams(enable_metrics=True, enable_usage_metrics=True))

    @transport.event_handler("on_client_connected")
    async def on_connected(transport, client):
        logger.info("client connected")
        context.add_message({"role": "user", "content": GREETING_REQUEST})
        await task.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_client_disconnected")
    async def on_disconnected(transport, client):
        logger.info("client disconnected")
        await task.cancel()

    await PipelineRunner(handle_sigint=runner_args.handle_sigint).run(task)

    try:  # the call is over: keep a short summary for next time
        saved = await asyncio.to_thread(memory.summarize_call, context.get_messages(), LLAMA_URL, GREETING_REQUEST)
        if saved:
            logger.info("memory: conversation summary saved")
    except Exception as e:
        logger.warning(f"memory: could not summarize the call: {e}")


if __name__ == "__main__":
    from pipecat.runner.run import main
    main()
