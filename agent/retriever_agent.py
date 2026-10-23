import json
from pathlib import Path

import numpy as np
import torch
from autogen import Agent, ConversableAgent

from agent.page_memory import PageMemory
from modules.page_retrieval import retrieve_pages


class RetrieverAgent(ConversableAgent):
    def __init__(self, args, embedding_model, embedding_processor, embedding_lock,
                 **kwargs):
        super().__init__(name="RetrieverAgent", llm_config=False, **kwargs)
        self.args = args
        self.embedding_model = embedding_model
        self.embedding_processor = embedding_processor
        self.embedding_lock = embedding_lock
        self.device = torch.device(args.embedding_device)
        self.page_memory = {}
        self.question_context = {}
        self.accumulated_pages = {}
        self.register_reply(
            trigger=[Agent, None], reply_func=_generate_reply, position=0
        )


def _generate_reply(agent, messages, sender, config):
    message = json.loads(messages[-1]["content"])
    doc_id = message["doc_id"]
    question = message["question"]

    if message.get("response_type") == "query_update":
        updated = message.get("final_answer", [])
        if isinstance(updated, list) and updated:
            question = updated[0]
            notes = updated[1] if len(updated) > 1 else ""
            previous = agent.question_context.get(doc_id, "")
            agent.question_context[doc_id] = f"{previous}\n{notes}".strip()

    summary_path = Path(agent.args.summaries_dir) / f"{doc_id}.json"
    with summary_path.open(encoding="utf-8") as handle:
        summary_data = json.load(handle)
    all_summaries = summary_data.get("pages", {})

    memory_path = Path(agent.args.summaries_dir) / "doc_memory" / f"{doc_id}.json"
    document_memory = {}
    if memory_path.exists():
        with memory_path.open(encoding="utf-8") as handle:
            document_memory = json.load(handle)
    document_structure = document_memory.get("doc_structure", "")
    notes = agent.question_context.get(doc_id, "")
    if notes:
        document_structure += f"\n\nPrevious search notes:\n{notes}"

    embedding_name = f"{Path(doc_id).stem}.pt"
    page_embeddings = torch.load(
        Path(agent.args.embeddings_dir) / embedding_name,
        map_location=agent.device,
        weights_only=True,
    ).to(dtype=next(agent.embedding_model.parameters()).dtype)

    with agent.embedding_lock:
        query_batch = agent.embedding_processor.process_queries([question]).to(
            agent.device
        )
        with torch.no_grad():
            query_embedding = agent.embedding_model(**query_batch)
        scores = agent.embedding_processor.score_multi_vector(
            query_embedding, page_embeddings
        ).squeeze(0).tolist()

    normalized = np.asarray(scores, dtype=float)
    normalized = (
        (normalized - normalized.min())
        / (normalized.max() - normalized.min() + 1e-8)
    )

    if doc_id not in agent.page_memory:
        agent.page_memory[doc_id] = PageMemory(scores)
    else:
        agent.page_memory[doc_id].update(
            message.get("useful_pages", []),
            message.get("irrelevant_pages", []),
        )

    candidates = agent.page_memory[doc_id].get_top_k(
        agent.args.max_page_retrieval, normalized
    )
    candidate_summaries = {
        str(page): all_summaries[str(page)]
        for page in candidates
        if str(page) in all_summaries
    }

    selected, query_summary = retrieve_pages(
        question=question,
        page_summaries=candidate_summaries,
        doc_structure=document_structure,
        model=agent.args.retrieval_model,
        base_url=agent.args.retrieval_base_url,
        api_key=agent.args.api_key,
        prompt_file=agent.args.retrieval_prompt,
        max_tokens=agent.args.max_tokens_retrieval,
    )
    if not selected:
        selected = candidates[:agent.args.max_pages]

    accumulated = agent.accumulated_pages.setdefault(doc_id, [])
    seen = set(accumulated)
    accumulated.extend(page for page in selected if page not in seen)
    pages_for_qa = agent.page_memory[doc_id].rank_by_posterior(accumulated)
    pages_for_qa = pages_for_qa[:agent.args.max_pages]

    return True, json.dumps({
        "doc_id": doc_id,
        "question": question,
        "relevant_pages": pages_for_qa,
        "document_summary": (
            document_memory.get("doc_summary", "") or query_summary
        ),
    })
