import json
from pathlib import Path

from autogen import Agent, ConversableAgent

from modules.document_qa import (
    answer_from_pages,
    extract_page_list,
    parse_reasoning_response,
)
from utils.pdf import extract_page_texts


class ReasoningAgent(ConversableAgent):
    def __init__(self, args, **kwargs):
        super().__init__(name="ReasoningAgent", llm_config=False, **kwargs)
        self.args = args
        self.register_reply(
            trigger=[Agent, None], reply_func=_generate_reply, position=0
        )


def _generate_reply(agent, messages, sender, config):
    message = json.loads(messages[-1]["content"])
    doc_id = message["doc_id"]
    question = message["question"]
    pages = sorted(message.get("relevant_pages", [])[:agent.args.max_pages])
    pdf_path = Path(agent.args.documents_dir) / doc_id

    page_texts = extract_page_texts(pdf_path, pages)
    per_page_limit = max(1000, 65536 // max(len(pages), 1))
    page_texts = [text[:per_page_limit] for text in page_texts]

    response = answer_from_pages(
        question=question,
        pdf_path=str(pdf_path),
        page_numbers=pages,
        page_texts=page_texts,
        document_summary=message.get("document_summary", ""),
        model=agent.args.qa_model,
        base_url=agent.args.qa_base_url,
        api_key=agent.args.api_key,
        prompt_file=agent.args.qa_prompt,
        max_tokens=agent.args.max_tokens_qa,
        image_dpi=agent.args.image_dpi,
    )
    answer, response_type = parse_reasoning_response(response)
    return True, json.dumps({
        "doc_id": doc_id,
        "question": question,
        "final_answer": answer,
        "response_type": response_type,
        "useful_pages": extract_page_list(response or "", "useful_pages"),
        "irrelevant_pages": extract_page_list(response or "", "irrelevant_pages"),
    })
