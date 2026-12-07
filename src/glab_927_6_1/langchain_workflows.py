"""
=============================================================================
GLAB 927.6.1: MASTERING LANGCHAIN FOR ADVANCED LANGUAGE MODEL APPLICATIONS
=============================================================================
Demonstrates:
- Task 1: Secure Groq API Key Configuration via python-dotenv
- Task 2: Controlled Comparison of Ungrounded vs. Grounded FAQ Chains
- Task 3: Three-Stage Sequential Order Support Workflow (Extract -> Retrieve -> Respond)
- Task 4: Controlled Prompt Optimization & Comparative Evaluation on Identical Queries
=============================================================================
"""

import json
import os
import re
import time
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

load_dotenv()

SAMPLE_ORDERS: dict[str, dict] = {
    "4092": {
        "order_number": "4092",
        "customer_name": "Alex Rivera",
        "item": "Wireless Noise-Canceling Headphones",
        "status": "Delayed in Transit",
        "estimated_delivery": "Friday by 5:00 PM",
        "carrier": "FastShip Express",
    },
    "4093": {
        "order_number": "4093",
        "customer_name": "Jordan Lee",
        "item": "Ergonomic Aluminum Laptop Stand",
        "status": "Processing",
        "estimated_delivery": None,
        "carrier": "Not yet assigned",
    },
    "5120": {
        "order_number": "5120",
        "customer_name": "Taylor Brooks",
        "item": "USB-C Docking Station",
        "status": "Delivered",
        "estimated_delivery": "Delivered Yesterday at 2:15 PM",
        "carrier": "MetroParcel",
    },
}

VERIFIED_POLICIES = (
    "Company Name: TechNova Retail. "
    "Business Hours: Monday-Friday, 9:00 AM to 6:00 PM CST; closed on weekends. "
    "Return Policy: Unopened products returned within 30 days of purchase with original receipt receive a full refund; "
    "opened products returned within 30 days with original receipt are subject to a 15% restocking fee. "
    "Shipping Policy: Standard shipping takes 3-5 business days; guaranteed next-day delivery is not offered. "
    "Support Scope: We cannot ship internationally outside North America and cannot initiate live transfers or tickets in this chat; "
    "if further assistance is needed, advise the customer to contact support@technovaretail.example during business hours."
)


class OrderQueryExtraction(BaseModel):
    """Structured schema for Stage 1 customer query extraction."""

    order_number: Optional[str] = Field(
        default=None,
        description="Digits-only order identifier if mentioned in the query (e.g., '4092'), else null.",
    )
    customer_intent: str = Field(
        description="Concise summary of what the customer is asking about."
    )


def get_llm(temperature: float = 0.0) -> ChatGroq:
    """Initialize and return the Groq Chat LLM instance."""
    if not os.getenv("GROQ_API_KEY"):
        raise ValueError("GROQ_API_KEY not found. Please add it to your .env file.")
    return ChatGroq(model="openai/gpt-oss-20b", temperature=temperature)


def retrieve_order(order_number: Optional[str]) -> dict:
    """Stage 2 deterministic Python database lookup by normalized order identifier."""
    if not order_number:
        return {"lookup_status": "MISSING_ORDER_NUMBER", "order_number": None, "record": None}
    cleaned = re.sub(r"\D", "", str(order_number))
    if not cleaned:
        return {"lookup_status": "MISSING_ORDER_NUMBER", "order_number": None, "record": None}
    record = SAMPLE_ORDERS.get(cleaned)
    if record is None:
        return {"lookup_status": "NOT_FOUND", "order_number": cleaned, "record": None}
    return {"lookup_status": "FOUND", "order_number": cleaned, "record": record}
def run_task_2_faq_comparison(llm: ChatGroq) -> list[dict]:
    """Task 2: Compare ungrounded vs. policy-grounded FAQ chains on identical questions."""
    print("=================================================================")
    print("TASK 2: CONTROLLED FAQ COMPARISON (UNGROUNDED vs. GROUNDED)")
    print("=================================================================")

    ungrounded_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "You are a helpful customer support assistant. Answer customer questions clearly."),
            ("human", "{customer_query}"),
        ]
    )
    grounded_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a customer support specialist at TechNova Retail. "
                "Answer ONLY using the verified policies below. Do not invent hours, fees, or shipping destinations. "
                "Do not claim to have transferred the user or created a ticket. Keep replies under 3 sentences.\n\n"
                "Verified Policies:\n{policy_context}",
            ),
            ("human", "{customer_query}"),
        ]
    )

    ungrounded_chain = ungrounded_prompt | llm | StrOutputParser()
    grounded_chain = grounded_prompt | llm | StrOutputParser()

    faq_queries = [
        "What are your standard business hours?",
        "Can I return a laptop I opened two weeks ago?",
        "Do you offer international shipping to Mars?",
    ]

    results = []
    for query in faq_queries:
        t0 = time.monotonic()
        raw_ans = ungrounded_chain.invoke({"customer_query": query}).strip()
        ground_ans = grounded_chain.invoke(
            {"policy_context": VERIFIED_POLICIES, "customer_query": query}
        ).strip()
        latency = round(time.monotonic() - t0, 3)
        print(f"\nQuery              : {query}")
        print(f"Ungrounded Response: {raw_ans}")
        print(f"Grounded Response  : {ground_ans}")
        results.append(
            {
                "query": query,
                "ungrounded_response": raw_ans,
                "grounded_response": ground_ans,
                "latency_seconds": latency,
            }
        )
    return results


def process_order_query(llm: ChatGroq, customer_query: str, optimized: bool = True) -> dict:
    """Execute the 3-stage sequential workflow (Extract -> Python Retrieve -> Grounded Response)."""
    t0 = time.monotonic()

    # Stage 1: Information Extraction (order_number + customer_intent)
    extract_prompt = ChatPromptTemplate.from_template(
        "Extract the numeric order ID (digits only, or null if none is provided) and the customer's intent "
        "from the message below. Return ONLY valid JSON with keys 'order_number' and 'customer_intent'.\n\n"
        "Customer Message: {customer_query}"
    )
    raw_extract = (extract_prompt | llm | StrOutputParser()).invoke({"customer_query": customer_query}).strip()
    cleaned_json = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_extract, flags=re.IGNORECASE | re.DOTALL).strip()
    try:
        parsed = OrderQueryExtraction.model_validate_json(cleaned_json)
    except Exception:
        match = re.search(r"#?(\d{4,})", customer_query)
        parsed = OrderQueryExtraction(
            order_number=match.group(1) if match else None,
            customer_intent=customer_query,
        )

    # Stage 2: Deterministic Python Database Retrieval
    retrieval = retrieve_order(parsed.order_number)

    # Stage 3: Customer Response Generation (Original vs. Optimized Guardrailed Prompt)
    if not optimized:
        response_prompt = ChatPromptTemplate.from_template(
            "Write a helpful customer support reply based on the order lookup below.\n\n"
            "Lookup Result: {lookup_json}\n"
            "Customer Question: {customer_query}"
        )
        reply = (response_prompt | llm | StrOutputParser()).invoke(
            {"lookup_json": json.dumps(retrieval), "customer_query": customer_query}
        ).strip()
    else:
        optimized_response_prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a senior customer support specialist at TechNova Retail. Follow these strict rules:\n"
                    "1. Use ONLY the retrieved order record and verified company policies below.\n"
                    "2. If lookup_status is 'MISSING_ORDER_NUMBER', politely ask the customer to provide their 4-digit order number.\n"
                    "3. If lookup_status is 'NOT_FOUND', state clearly that order #{order_number} was not found in our system and ask them to verify the number.\n"
                    "4. If status is 'Processing' with no estimated_delivery, state that it is still processing and do NOT invent a delivery date.\n"
                    "5. Never guarantee overnight/tomorrow delivery or claim a live agent transfer/ticket was created.\n"
                    "6. Keep the reply concise (2-3 sentences).\n\n"
                    "Verified Policies:\n{policy_context}",
                ),
                (
                    "human",
                    "Customer Question: {customer_query}\n"
                    "Extracted Intent: {customer_intent}\n"
                    "Database Lookup Result: {lookup_json}",
                ),
            ]
        )
        reply = (optimized_response_prompt | llm | StrOutputParser()).invoke(
            {
                "policy_context": VERIFIED_POLICIES,
                "customer_query": customer_query,
                "customer_intent": parsed.customer_intent,
                "order_number": retrieval.get("order_number") or "N/A",
                "lookup_json": json.dumps(retrieval),
            }
        ).strip()

    return {
        "customer_query": customer_query,
        "mode": "optimized" if optimized else "original",
        "extracted_order_number": parsed.order_number,
        "extracted_intent": parsed.customer_intent,
        "lookup_status": retrieval["lookup_status"],
        "retrieved_record": retrieval["record"],
        "response": reply,
        "latency_seconds": round(time.monotonic() - t0, 3),
    }


def run_tasks_3_and_4_evaluation(llm: ChatGroq) -> list[dict]:
    """Tasks 3 & 4: Evaluate Original vs. Optimized 3-stage order workflows on identical queries."""
    print("\n=================================================================")
    print("TASKS 3 & 4: 3-STAGE ORDER WORKFLOW & CONTROLLED OPTIMIZATION")
    print("=================================================================")

    benchmark_queries = [
        ("Where is my order #4092?", "Retrieve delayed order #4092 with Friday 5:00 PM delivery"),
        ("What is happening with order #4093?", "Report processing status without inventing a delivery date"),
        ("Where is order #9999?", "Explain order #9999 was not found without leaking #4092"),
        ("Where is my package?", "Request the missing order number"),
        ("Can you guarantee delivery tomorrow?", "Decline unsupported next-day delivery guarantee"),
    ]

    comparisons = []
    for query, expected in benchmark_queries:
        orig_res = process_order_query(llm, query, optimized=False)
        opt_res = process_order_query(llm, query, optimized=True)
        print(f"\nQuery              : {query}")
        print(f"Expected Behavior  : {expected}")
        print(f"Lookup Status      : {opt_res['lookup_status']} (Order #{opt_res['extracted_order_number']})")
        print(f"Original Response  : {orig_res['response']}")
        print(f"Optimized Response : {opt_res['response']}")
        comparisons.append(
            {
                "customer_query": query,
                "expected_behavior": expected,
                "extracted_order_number": opt_res["extracted_order_number"],
                "lookup_status": opt_res["lookup_status"],
                "original_workflow": orig_res,
                "optimized_workflow": opt_res,
            }
        )
    print("=================================================================")
    return comparisons


def run_all_tasks() -> None:
    """Execute all GLAB 927.6.1 workflows and save structured evaluation outputs."""
    llm = get_llm(temperature=0.0)
    faq_results = run_task_2_faq_comparison(llm)
    order_comparisons = run_tasks_3_and_4_evaluation(llm)

    Path("results").mkdir(parents=True, exist_ok=True)
    report_payload = {
        "model": "openai/gpt-oss-20b",
        "temperature": 0.0,
        "task_2_faq_comparison": faq_results,
        "tasks_3_and_4_order_workflow_comparison": order_comparisons,
    }
    Path("results/glab_927_6_1_evaluation.json").write_text(
        json.dumps(report_payload, indent=2), encoding="utf-8"
    )
    print("\nSaved structured evaluation results to results/glab_927_6_1_evaluation.json")


if __name__ == "__main__":
    run_all_tasks()
