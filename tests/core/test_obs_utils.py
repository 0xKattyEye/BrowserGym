import pytest

from browsergym.utils.obs import flatten_axtree_to_str, flatten_dom_to_str


def _make_dom_snapshot():
    # strings:
    # 0: #document, 1: html, 2: body, 3: iframe, 4: p, 5: #text,
    # 6: bid, 7: "1", 8: "2", 9: "main doc", 10: "iframe doc", 11: "other doc"
    strings = [
        "#document",
        "html",
        "body",
        "iframe",
        "p",
        "#text",
        "bid",
        "1",
        "2",
        "main doc",
        "iframe doc",
        "other doc",
    ]

    # doc 0: main document containing <p>main doc</p> with bid="1" on body
    doc_main = {
        "nodes": {
            "nodeType": [9, 1, 1, 1, 3],
            "nodeName": [0, 1, 2, 4, 5],
            "nodeValue": [-1, -1, -1, -1, 9],
            "parentIndex": [-1, 0, 1, 2, 3],
            "attributes": [[], [], [6, 7], [], []],
            "contentDocumentIndex": {"index": [], "value": []},
        }
    }
    doc_iframe = {
        "nodes": {
            "nodeType": [9, 1, 1, 3],
            "nodeName": [0, 1, 2, 5],
            "nodeValue": [-1, -1, -1, 10],
            "parentIndex": [-1, 0, 1, 2],
            "attributes": [[], [], [], []],
            "contentDocumentIndex": {"index": [], "value": []},
        }
    }
    doc_other = {
        "nodes": {
            "nodeType": [9, 1, 1, 3],
            "nodeName": [0, 1, 2, 5],
            "nodeValue": [-1, -1, -1, 11],
            "parentIndex": [-1, 0, 1, 2],
            "attributes": [[], [], [], []],
            "contentDocumentIndex": {"index": [], "value": []},
        }
    }
    return {"strings": strings, "documents": [doc_main, doc_iframe, doc_other]}


def _make_axtree():
    return {
        "nodes": [
            {
                "nodeId": "root",
                "role": {"value": "RootWebArea"},
                "name": {"value": "Page"},
                "browsergym_id": "1",
                "childIds": ["btn-hidden", "btn-visible"],
            },
            {
                "nodeId": "btn-hidden",
                "role": {"value": "button"},
                "name": {"value": "Hidden"},
                "browsergym_id": "2",
                "childIds": [],
            },
            {
                "nodeId": "btn-visible",
                "role": {"value": "button"},
                "name": {"value": "Visible"},
                "browsergym_id": "3",
                "childIds": [],
            },
        ]
    }


def test_flatten_dom_hide_bid_if_invisible_requires_extra_properties():
    dom = _make_dom_snapshot()
    with pytest.raises(ValueError, match="extra_properties argument required"):
        flatten_dom_to_str(dom, hide_bid_if_invisible=True)


def test_flatten_axtree_hide_bid_if_invisible_requires_extra_properties():
    axtree = _make_axtree()
    with pytest.raises(ValueError, match="extra_properties argument required"):
        flatten_axtree_to_str(axtree, hide_bid_if_invisible=True)


def test_hide_bid_if_invisible_handles_none_visibility():
    dom = _make_dom_snapshot()
    axtree = _make_axtree()
    extra_props = {
        "1": {"visibility": None, "bbox": None, "clickable": False, "set_of_marks": False},
        "2": {"visibility": 0.0, "bbox": None, "clickable": False, "set_of_marks": False},
        "3": {"visibility": 1.0, "bbox": None, "clickable": True, "set_of_marks": True},
    }

    dom_str = flatten_dom_to_str(dom, extra_properties=extra_props, hide_bid_if_invisible=True)
    assert 'bid="1"' not in dom_str

    ax_str = flatten_axtree_to_str(axtree, extra_properties=extra_props, hide_bid_if_invisible=True)
    assert "[1]" not in ax_str
    assert "[2]" not in ax_str
    assert "[3] button 'Visible'" in ax_str


def test_flatten_dom_skips_negative_iframe_content_document_index():
    dom = _make_dom_snapshot()
    # Mark the <body> (node 2) as having an iframe whose contentDocumentIndex is -1
    dom["documents"][0]["nodes"]["contentDocumentIndex"] = {"index": [2], "value": [-1]}

    html = flatten_dom_to_str(dom)

    assert "main doc" in html
    assert "other doc" not in html

    # Valid sub_document_idx == 1 must still render the iframe document
    dom["documents"][0]["nodes"]["contentDocumentIndex"] = {"index": [2], "value": [1]}
    html_with_iframe = flatten_dom_to_str(dom)
    assert "main doc" in html_with_iframe
    assert "iframe doc" in html_with_iframe
    assert "other doc" not in html_with_iframe
