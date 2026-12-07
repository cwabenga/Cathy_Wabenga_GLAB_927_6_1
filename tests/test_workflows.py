from glab_927_6_1.langchain_workflows import retrieve_order, OrderQueryExtraction


def test_retrieve_order_found():
    res = retrieve_order("#4092")
    assert res["lookup_status"] == "FOUND"
    assert res["record"]["item"] == "Wireless Noise-Canceling Headphones"


def test_retrieve_order_not_found():
    res = retrieve_order("9999")
    assert res["lookup_status"] == "NOT_FOUND"
    assert res["record"] is None


def test_retrieve_order_missing():
    res = retrieve_order(None)
    assert res["lookup_status"] == "MISSING_ORDER_NUMBER"
    assert res["record"] is None


def test_pydantic_order_extraction():
    item = OrderQueryExtraction.model_validate_json('{"order_number": "4093", "customer_intent": "Check status"}')
    assert item.order_number == "4093"
