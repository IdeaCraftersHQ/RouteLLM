"""
Based on https://github.com/vllm-project/vllm/blob/main/examples/gradio_openai_chatbot_webserver.py
"""

import argparse
import re

import gradio as gr
from openai import OpenAI


def build_parser():
    parser = argparse.ArgumentParser(description="Chatbot Interface for RouteLLM")
    parser.add_argument(
        "--model-url", type=str, default="http://localhost:6060/v1", help="Model URL"
    )
    parser.add_argument(
        "-r", "--router", type=str, required=True, help="Router name to use for the chatbot"
    )
    parser.add_argument(
        "--threshold", type=float, required=True, help="Cost threshold to use for routing"
    )
    parser.add_argument("--temp", type=float, default=0.8, help="Temperature for text generation")
    parser.add_argument(
        "--stop-token-ids", type=str, default="", help="Comma-separated stop token IDs"
    )
    parser.add_argument(
        "--host", type=str, default=None, help="Address to bind (gradio default: 127.0.0.1)"
    )
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument(
        "--share",
        action="store_true",
        help=(
            "Publish a public gradio share link. Anyone with the URL can chat "
            "through this router and spend its endpoints' keys. Off by default."
        ),
    )
    return parser


def make_predict(client, stop_token_ids):
    def predict(message, history, threshold, router, temperature):
        # Convert chat history to OpenAI format
        history_openai_format = [{"role": "system", "content": "You are a helpful AI assistant."}]
        for human, assistant in history:
            history_openai_format.append({"role": "user", "content": human})
            history_openai_format.append(
                {
                    "role": "assistant",
                    # Remove model name from response
                    "content": re.sub(r"^\[.*?\]\s*", "", assistant),
                }
            )
        history_openai_format.append({"role": "user", "content": message})

        stream = client.chat.completions.create(
            model=f"router-{router}-{threshold}",
            messages=history_openai_format,
            temperature=temperature,
            stream=True,
            extra_body={"repetition_penalty": 1, "stop_token_ids": stop_token_ids},
        )

        # Yield the accumulated text; gradio replaces the message each time.
        partial_message = ""
        for i, chunk in enumerate(stream):
            if i == 0:
                partial_message += f"[{chunk.model}]\n"
                yield partial_message
            partial_message += chunk.choices[0].delta.content or ""
            yield partial_message

    return predict


def main(argv=None):
    args = build_parser().parse_args(argv)

    client = OpenAI(api_key="EMPTY", base_url=args.model_url)
    stop_token_ids = [int(id.strip()) for id in args.stop_token_ids.split(",") if id.strip()]

    gr.ChatInterface(
        make_predict(client, stop_token_ids),
        additional_inputs=[
            gr.Number(label="Threshold", value=args.threshold),
            gr.Textbox(label="Router", value=args.router),
            gr.Slider(label="Temperature", minimum=0, maximum=1, value=args.temp, step=0.1),
        ],
    ).queue().launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
