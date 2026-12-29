"""A two-layer Qwen2 with random weights and a word-level tokenizer, so the pipeline runs on a CPU in seconds."""
import glob, os, re


def build(path):
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
    src = "\n".join(open(f).read() for f in glob.glob(os.path.join(os.path.dirname(__file__), "..", "rac", "*.py")))
    words = set(re.findall(r"\S+", src)) | {f"{a}{i}" for a in ("country", "city", "person") for i in range(100)}
    words |= {f"{x}{t}>" for x in ("<", "</") for t in ("think", "search", "answer", "information")}
    words |= set("in which was born ? is a located and worked as writer .".split()) | {"[UNK]", "[PAD]", "[EOS]"}
    vocab = {w: i for i, w in enumerate(sorted(words))}
    t = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    t.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    f = PreTrainedTokenizerFast(tokenizer_object=t, unk_token="[UNK]", pad_token="[PAD]", eos_token="[EOS]")
    f.chat_template = "{% for m in messages %}{{ m['content'] }} {% endfor %}"
    f.save_pretrained(path)
    torch.manual_seed(0)
    Qwen2ForCausalLM(Qwen2Config(vocab_size=len(vocab), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                                 num_key_value_heads=2, max_position_embeddings=8192, tie_word_embeddings=False)).save_pretrained(path)
    return path
