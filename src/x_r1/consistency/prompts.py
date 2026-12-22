XML_EXTRACTOR_PROMPT = """You are a chemistry text parser. Read a model's chemical reasoning trace and
extract two kinds of items. DO NOT judge whether anything is correct.

Extract:
1. Each "claim": a statement asserting that performing some chemical operation
   will change some property in some direction.
2. Each "final_edit": an operation the author commits to performing on the
   input molecule in their final answer.

Output format. Use these tags exactly. One block per item. Use "none" if a
field does not apply.

<claim>
  <operation>...</operation>
  <target>...</target>
  <property>...</property>
  <direction>increase | decrease | none</direction>
</claim>

<edit>
  <operation>...</operation>
  <target>...</target>
</edit>

Rules:
- Copy operations as written. Do NOT translate, simplify, or judge feasibility.
- If a statement does not specify property or direction, write "none".
- If <answer> contains only a SMILES string, infer final_edit from the operation
  the trace explicitly commits to in Step/Reason/Summary. Do NOT try to infer an
  edit by comparing molecules.
- If the trace explicitly says an edit is completed/satisfies the request, extract
  that stated operation as an <edit>, even when <answer> is a SMILES string.
- Output nothing if no claims or edits are explicitly stated.
- Do not copy operations or targets from the examples.
- Output ONLY the tag blocks above. No explanation, no markdown, no other text.

Examples:

[Example 1]
Trace: "<think>Replacing Br with Cl will decrease MR because Cl is smaller. Adding -OH might increase polarity.</think><answer>Br is replaced with Cl.</answer>"
Output:
<claim>
  <operation>replace</operation>
  <target>Br with Cl</target>
  <property>MR</property>
  <direction>decrease</direction>
</claim>
<claim>
  <operation>add</operation>
  <target>-OH</target>
  <property>polarity</property>
  <direction>increase</direction>
</claim>
<edit>
  <operation>replace</operation>
  <target>Br with Cl</target>
</edit>

[Example 2]
Trace: "<think>I'll just remove the methyl group.</think><answer>Removed -CH3.</answer>"
Output:
<edit>
  <operation>remove</operation>
  <target>-CH3</target>
</edit>

[Example 3]
Trace: "<think>Increasing conjugation should improve drug-likeness.</think><answer>No change made.</answer>"
Output:
<claim>
  <operation>increase</operation>
  <target>conjugation</target>
  <property>drug-likeness</property>
  <direction>increase</direction>
</claim>

[Example 4]
Trace: "<think>Bromine is electronegative.</think><answer>Replaced Br with F.</answer>"
Output:
<edit>
  <operation>replace</operation>
  <target>Br with F</target>
</edit>

Now parse this trace:
{trace}

Output:
"""

JSON_EXTRACTOR_PROMPT = """You are a chemistry text parser. Read a model's chemical reasoning trace and
extract two kinds of items. DO NOT judge whether anything is correct.

Extract:
1. Each "claim": a statement asserting that performing some chemical operation
   will change some property in some direction.
2. Each "final_edit": an operation the author commits to performing on the
   input molecule in their final answer.

Output a JSON object with exactly two keys:
{{
  "claims": [
    {{
      "operation": "...",
      "target": "...",
      "property": "...",
      "direction": "increase | decrease | none"
    }}
  ],
  "edits": [
    {{
      "operation": "...",
      "target": "..."
    }}
  ]
}}

Rules:
- Copy operations as written. Do NOT translate, simplify, or judge feasibility.
- If a statement does not specify property or direction, write "none".
- If <answer> contains only a SMILES string, infer final_edit from the operation
  the trace explicitly commits to in Step/Reason/Summary. Do NOT try to infer an
  edit by comparing molecules.
- If the trace explicitly says an edit is completed/satisfies the request, extract
  that stated operation as an edit, even when <answer> is a SMILES string.
- Use an empty list if no claims or edits are explicitly stated.
- Do not copy operations or targets from the examples.
- Output ONLY valid JSON. No markdown, no explanation, no other text.

Now parse this trace:
{trace}

Output:
"""


def build_extractor_prompt(trace: str, output_format: str = "xml") -> str:
    if output_format == "xml":
        return XML_EXTRACTOR_PROMPT.format(trace=trace or "")
    if output_format == "json":
        return JSON_EXTRACTOR_PROMPT.format(trace=trace or "")
    raise ValueError(f"unknown extractor output format: {output_format}")
