/**
 * Go through all DOM elements in the frame (including shadowDOMs),
 * and cleanup previously stored data in ARIA attributes.
 */
() => {
    const BID_REGEX = /^browsergym_id[^\s]*\s/;

    // get all DOM elements in the current frame (does not include elements in shadowDOMs)
    // traverse in pre-order DFS using an explicit stack to splice shadowDOM children in O(N)
    const root_elems = document.querySelectorAll('*');
    const stack = new Array(root_elems.length);
    for (let j = root_elems.length - 1, k = 0; j >= 0; j--, k++) {
        stack[k] = root_elems[j];
    }

    while (stack.length > 0) {
        const elem = stack.pop();
        // add shadowDOM elements in pre-order (preserving exact traversal order without O(N) copies)
        if (elem.shadowRoot !== null && elem.shadowRoot !== undefined) {
            const shadow_elems = elem.shadowRoot.querySelectorAll("*");
            for (let j = shadow_elems.length - 1; j >= 0; j--) {
                stack.push(shadow_elems[j]);
            }
        }
        // Hack: remove custom data stored in ARIA attributes
        //  - elem_global_id: global browsergym identifier
        pop_bid_from_attribute(elem, "aria-description");
        pop_bid_from_attribute(elem, "aria-roledescription");  // fallback for generic nodes
    }

    function pop_bid_from_attribute(el, attr) {
        const content = el.getAttribute(attr);
        if (content !== null && content.startsWith("browsergym_id")) {
            const match = BID_REGEX.exec(content);
            if (match !== null) {
                const original_content = content.slice(match[0].length);
                if (original_content) {
                    el.setAttribute(attr, original_content);
                } else {
                    el.removeAttribute(attr);
                }
            }
        }
    }
}
