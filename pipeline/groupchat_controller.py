import json

from autogen import GroupChat, GroupChatManager

from agent.reasoning_agent import ReasoningAgent
from agent.retriever_agent import RetrieverAgent


def create_groupchat(args, embedding_model, embedding_processor, embedding_lock):
    retriever = RetrieverAgent(
        args,
        embedding_model=embedding_model,
        embedding_processor=embedding_processor,
        embedding_lock=embedding_lock,
    )
    reasoner = ReasoningAgent(args)
    groupchat = GroupChat(
        agents=[retriever, reasoner],
        messages=[],
        max_round=args.max_rounds,
    )

    def select_speaker(last_speaker, _groupchat):
        if last_speaker is None:
            return retriever
        return reasoner if last_speaker == retriever else retriever

    def is_terminal(message):
        try:
            content = message.get("content", "")
            return json.loads(content).get("response_type") in {
                "answer",
                "not_answerable",
            }
        except Exception:
            return False

    groupchat.select_speaker = select_speaker
    return GroupChatManager(
        groupchat=groupchat,
        llm_config=False,
        is_termination_msg=is_terminal,
    )
