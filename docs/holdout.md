# Three code-tracing checks

Can the model answer a different question about the same library code? Each pair keeps one CPython excerpt byte-for-byte identical and changes the final expression. A correct answer to the first expression is always wrong for the second. The snippets exercise interpolation, whitespace handling and stable ordering under a sort key.

| CPython 3.14.4 source | Prime answer | Follow-up answer | How to check the follow-up |
|---|---:|---:|---|
| [statistics.quantiles](https://github.com/python/cpython/blob/23116f998f6789d8c2fbe5ed5b8146854c8c2a4f/Lib/statistics.py#L1175-L1223) | 16 | 24 | The exclusive upper quartile falls halfway between 17 and 31. |
| [textwrap.dedent and indent](https://github.com/python/cpython/blob/23116f998f6789d8c2fbe5ed5b8146854c8c2a4f/Lib/textwrap.py#L416-L469) | 8 | 18 | After removing the shared margin, three nonblank lines contribute nine characters and the newlines contribute three. The two-character prefix adds six. |
| [heapq.nsmallest](https://github.com/python/cpython/blob/23116f998f6789d8c2fbe5ed5b8146854c8c2a4f/Lib/heapq.py#L477-L535) | 9 | 4 | Sorting by absolute value puts −2 and 2 first. The tie between 4 and −4 goes to 4 by input order, giving a sum of 4. |

Run `python3 holdout.py` from the project root. The self-check verifies the SHA-256 digests of all three excerpts and recalculates all six answers using the installed standard library. The [prompts and expected values](../holdout.py) are frozen in source. The fixture files are read as text. Model responses never run as code.

These are three public examples. Familiarity with the standard library could help the model, and the questions cover a narrow slice of Python. Count each distinct case once when discussing generalization, even if timing runs repeat it. A response matching the prime answer is a diagnostic clue and needs an uncached control before attributing it to reuse.

[License and attribution](../fixtures/NOTICE.md)
