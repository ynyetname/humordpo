import statistics
from transformers import AutoTokenizer
from data import _load_raw, example_to_pair

tok = AutoTokenizer.from_pretrained("gpt2")
pairs = [example_to_pair(ex) for ex in _load_raw("train")]

lens = [(len(tok(p["chosen"], add_special_tokens=False)["input_ids"]),
         len(tok(p["rejected"], add_special_tokens=False)["input_ids"]))
        for p in pairs]

flat = [x for ab in lens for x in ab]
diffs = [abs(a - b) for a, b in lens]

print("caption tokens  -> median", statistics.median(flat),
      "| p99", sorted(flat)[int(0.99 * len(flat))], "| max", max(flat))
print("pair length gap -> median", statistics.median(diffs),
      "| p99", sorted(diffs)[int(0.99 * len(diffs))], "| max", max(diffs))
print("dropped by 80-token cap:", sum(1 for a, b in lens if max(a, b) > 80))
print("dropped by 30-token gap:", sum(1 for a, b in lens if abs(a - b) > 30))