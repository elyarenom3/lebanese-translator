import os
import sys
import re
import json
import math
import shutil
import random
import unicodedata
import subprocess
from collections import Counter, defaultdict

try:
    import pandas as pd
except Exception:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "pandas"])
    import pandas as pd

try:
    import numpy as np
except Exception:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "numpy"])
    import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import Dataset, DataLoader
    from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
except Exception:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "torch"])
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import Dataset, DataLoader
    from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

try:
    from sacrebleu.metrics import CHRF
except Exception:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "sacrebleu"])
    from sacrebleu.metrics import CHRF

SRC_COLUMN = "arabizi"
TGT_COLUMN = "arabic"
BASE_OUTPUT_DIR = "/content/drive/MyDrive/COLAB"
OUTPUT_SUBDIR = "translit_arabizi_to_arabic_charlevel"
ARCHIVE_NAME = "translit_arabizi_to_arabic_charlevel"
SEED = 42
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1
EMBED_DIM = 128
HIDDEN_DIM = 256
NUM_LAYERS = 2
DROPOUT = 0.25
BATCH_SIZE = 64
NUM_EPOCHS = 35
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-5
TEACHER_FORCING_RATIO = 0.6
GRAD_CLIP = 1.0
NUM_BEAMS = 5
PATIENCE = 7
MIN_TEACHER_FORCING = 0.1
HARD_MAX_SRC_LEN = 220
HARD_MAX_TGT_LEN = 220
REMOVE_EMOJIS = True
KEEP_PUNCTUATION = True
SPECIAL_TOKENS = {"PAD": "<pad>", "BOS": "<bos>", "EOS": "<eos>", "UNK": "<unk>"}

ARABIC_DIACRITICS_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
MULTISPACE_RE = re.compile(r"\s+")
ZERO_WIDTH_RE = re.compile(r"[\u200B-\u200F\u202A-\u202E\u2060\uFEFF]")
EMOJI_RE = re.compile(
    "["
    "\U0001f1e0-\U0001f1ff"
    "\U0001f300-\U0001f5ff"
    "\U0001f600-\U0001f64f"
    "\U0001f680-\U0001f6ff"
    "\U0001f700-\U0001f77f"
    "\U0001f780-\U0001f7ff"
    "\U0001f800-\U0001f8ff"
    "\U0001f900-\U0001f9ff"
    "\U0001fa00-\U0001faff"
    "\U00002700-\U000027bf"
    "\U00002600-\U000026ff"
    "]+",
    flags=re.UNICODE,
)

ARABIC_DIGIT_MAP = str.maketrans(
    {
        "٠": "0",
        "١": "1",
        "٢": "2",
        "٣": "3",
        "٤": "4",
        "٥": "5",
        "٦": "6",
        "٧": "7",
        "٨": "8",
        "٩": "9",
        "۰": "0",
        "۱": "1",
        "۲": "2",
        "۳": "3",
        "۴": "4",
        "۵": "5",
        "۶": "6",
        "۷": "7",
        "۸": "8",
        "۹": "9",
    }
)

PUNCT_MAP = str.maketrans(
    {
        "،": ",",
        "؛": ";",
        "؟": "?",
        "٪": "%",
        "«": '"',
        "»": '"',
        "“": '"',
        "”": '"',
        "„": '"',
        "‟": '"',
        "’": "'",
        "‘": "'",
        "`": "'",
        "´": "'",
        "…": "...",
        "‐": "-",
        "-": "-",
        "–": "-",
        "—": "-",
        "ـ": "",
    }
)

DEFAULT_EXAMPLES = [
    "keef kenit sayfiytik?",
    "baddi rou7 3al beit",
    "shu 3am ta3mil halla2?",
    "mar7aba keefak",
    "allah y3atik el 3afye",
]


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


seed_everything(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP_ENABLED = torch.cuda.is_available()
SCALER = torch.cuda.amp.GradScaler(enabled=AMP_ENABLED)


def in_colab():
    try:
        import google.colab

        return True
    except Exception:
        return False


def resolve_paths():
    if in_colab():
        from google.colab import files, drive

        uploaded = files.upload()
        if not uploaded:
            raise RuntimeError("No file was uploaded.")
        drive.mount("/content/drive")
        data_filename = next(iter(uploaded))
        data_path = f"/content/{data_filename}"
        base_output_dir = BASE_OUTPUT_DIR
    else:
        if len(sys.argv) > 1:
            data_path = sys.argv[1]
        else:
            data_path = os.environ.get("DATA_PATH", "")
        if not data_path:
            raise RuntimeError("Provide the CSV path as argv[1] or set DATA_PATH.")
        data_filename = os.path.basename(data_path)
        base_output_dir = os.environ.get("BASE_OUTPUT_DIR", "/mnt/data")
    output_dir = os.path.join(base_output_dir, OUTPUT_SUBDIR)
    os.makedirs(output_dir, exist_ok=True)
    return data_filename, data_path, base_output_dir, output_dir


def remove_emojis(text):
    return EMOJI_RE.sub("", text)


def standardize_text(text):
    if not isinstance(text, str):
        text = str(text)
    text = unicodedata.normalize("NFKC", text)
    text = ZERO_WIDTH_RE.sub("", text)
    if REMOVE_EMOJIS:
        text = remove_emojis(text)
    text = text.translate(ARABIC_DIGIT_MAP)
    text = text.translate(PUNCT_MAP)
    text = text.replace("\u0640", "")
    text = text.replace("\r", " ").replace("\n", " ").replace("\t", " ")
    text = MULTISPACE_RE.sub(" ", text).strip()
    return text


def normalize_arabic(text):
    text = standardize_text(text)
    text = ARABIC_DIACRITICS_RE.sub("", text)
    text = re.sub(r"[\u0625\u0623\u0627\u0622]", "\u0627", text)
    text = text.replace("\u0649", "\u064a")
    text = text.replace("\u0640", "")
    text = MULTISPACE_RE.sub(" ", text).strip()
    return text


def normalize_arabizi(text):
    text = standardize_text(text)
    text = text.lower()
    text = text.replace("’", "'").replace("‘", "'")
    text = re.sub(r"\s*\.\.\.\s*", " ... ", text)
    text = re.sub(r"(.)\1{3,}", r"\1\1", text)
    text = MULTISPACE_RE.sub(" ", text).strip()
    return text


# CHANGE START
def make_src_group_key(text):
    text = normalize_arabizi(text)
    text = re.sub(r"[^A-Za-z0-9'\u0600-\u06FF\s]", " ", text)
    text = MULTISPACE_RE.sub(" ", text).strip()
    return text


def granularity_bucket(text):
    n_words = len(text.split())
    n_chars = len(text)
    if n_words == 1 and n_chars <= 18:
        return "word"
    if n_words <= 4 and n_chars <= 40:
        return "short_expr"
    return "sentence"


def bucket_series(values, max_bins):
    s = pd.Series(values)
    if len(s) == 0:
        return pd.Series(dtype=str)
    n_unique = int(s.nunique())
    if n_unique <= 1:
        return pd.Series(["b0"] * len(s), index=s.index)
    bins = min(max_bins, n_unique)
    ranked = s.rank(method="first")
    labels = [f"b{i}" for i in range(bins)]
    return pd.qcut(ranked, q=bins, labels=labels)


def build_group_metadata(df):
    rows = []
    grouped = df.groupby("src_group", sort=False)
    hard_chars = set("عحخقغءأإآؤئةى")
    for src_group, part in grouped:
        src = part["src_norm"].iloc[0]
        tgt = part["tgt_norm"].iloc[0]
        n_refs = int(part["tgt_norm"].nunique())
        n_words = len(src.split())
        n_chars = len(src)
        hard_flag = int(any(ch in hard_chars for ch in tgt))
        digit_flag = int(bool(re.search(r"[2356789]", src)))
        punct_flag = int(bool(re.search(r"[.,!?;:\"()\[\]{}\-]", src)))
        rows.append(
            {
                "src_group": src_group,
                "src_norm": src,
                "n_rows": int(len(part)),
                "n_refs": n_refs,
                "n_words": n_words,
                "n_chars": n_chars,
                "granularity": granularity_bucket(src),
                "hard_flag": hard_flag,
                "digit_flag": digit_flag,
                "punct_flag": punct_flag,
            }
        )

    meta = pd.DataFrame(rows)
    meta["len_bin"] = bucket_series(meta["n_chars"], 5).astype(str)
    meta["word_bin"] = bucket_series(meta["n_words"], 4).astype(str)
    meta["ref_bin"] = meta["n_refs"].clip(upper=4).astype(str)
    meta["stratum"] = (
        meta["granularity"].astype(str)
        + "|"
        + meta["len_bin"].astype(str)
        + "|"
        + meta["word_bin"].astype(str)
        + "|"
        + meta["ref_bin"].astype(str)
        + "|"
        + meta["hard_flag"].astype(str)
        + "|"
        + meta["digit_flag"].astype(str)
        + "|"
        + meta["punct_flag"].astype(str)
    )
    return meta


def grouped_stratified_split(df, train_ratio, val_ratio, test_ratio, seed):
    if not math.isclose(
        train_ratio + val_ratio + test_ratio, 1.0, rel_tol=1e-9, abs_tol=1e-9
    ):
        raise ValueError("Train/val/test ratios must sum to 1.")

    meta = build_group_metadata(df)
    rng = random.Random(seed)

    total_groups = len(meta)
    target_train = int(round(total_groups * train_ratio))
    target_val = int(round(total_groups * val_ratio))
    target_test = total_groups - target_train - target_val

    assignments = {"train": [], "val": [], "test": []}

    strata = list(meta.groupby("stratum", sort=False))
    rng.shuffle(strata)

    for _, part in strata:
        groups = part["src_group"].tolist()
        rng.shuffle(groups)
        n = len(groups)

        n_train = int(round(n * train_ratio))
        n_val = int(round(n * val_ratio))
        n_test = n - n_train - n_val

        if n >= 10:
            if n_val == 0:
                n_val = 1
            if n_test == 0:
                n_test = 1
            while n_train + n_val + n_test > n:
                n_train -= 1

        assignments["train"].extend(groups[:n_train])
        assignments["val"].extend(groups[n_train : n_train + n_val])
        assignments["test"].extend(groups[n_train + n_val :])

    for split in assignments:
        rng.shuffle(assignments[split])

    targets = {"train": target_train, "val": target_val, "test": target_test}

    changed = True
    while changed:
        changed = False
        for donor in ["train", "val", "test"]:
            for receiver in ["train", "val", "test"]:
                if donor == receiver:
                    continue
                if (
                    len(assignments[donor]) > targets[donor]
                    and len(assignments[receiver]) < targets[receiver]
                ):
                    assignments[receiver].append(assignments[donor].pop())
                    changed = True

    train_groups = set(assignments["train"])
    val_groups = set(assignments["val"])
    test_groups = set(assignments["test"])

    train_df = df[df["src_group"].isin(train_groups)].reset_index(drop=True)
    val_df = df[df["src_group"].isin(val_groups)].reset_index(drop=True)
    test_df = df[df["src_group"].isin(test_groups)].reset_index(drop=True)

    return train_df, val_df, test_df


def print_split_profile(df, name):
    meta = build_group_metadata(df)
    print(f"\n{name} profile")
    print(
        f"  granularity: {meta['granularity'].value_counts(normalize=True).round(3).to_dict()}"
    )
    print(f"  hard_flag:   {meta['hard_flag'].mean():.3f}")
    print(f"  digit_flag:  {meta['digit_flag'].mean():.3f}")
    print(f"  punct_flag:  {meta['punct_flag'].mean():.3f}")
    print(f"  avg_refs:    {meta['n_refs'].mean():.3f}")
    print(f"  len_p50:     {meta['n_chars'].median():.1f}")
    print(f"  len_p90:     {meta['n_chars'].quantile(0.9):.1f}")


# CHANGE END


ARABIZI_SEQ_MAP = [
    ("sh", "ش"),
    ("kh", "خ"),
    ("gh", "غ"),
    ("th", "ث"),
    ("dh", "ذ"),
    ("ch", "تش"),
    ("ph", "ف"),
    ("ou", "و"),
    ("oo", "و"),
    ("ee", "ي"),
    ("ii", "ي"),
    ("aa", "ا"),
]

ARABIZI_CHAR_MAP = {
    "2": "ء",
    "3": "ع",
    "4": "غ",
    "5": "خ",
    "6": "ط",
    "6'": "ظ",
    "7": "ح",
    "8": "غ",
    "9": "ص",
    "9'": "ض",
    "a": "ا",
    "b": "ب",
    "c": "ك",
    "d": "د",
    "e": "ي",
    "f": "ف",
    "g": "ج",
    "h": "ه",
    "i": "ي",
    "j": "ج",
    "k": "ك",
    "l": "ل",
    "m": "م",
    "n": "ن",
    "o": "و",
    "p": "ب",
    "q": "ق",
    "r": "ر",
    "s": "س",
    "t": "ت",
    "u": "و",
    "v": "ف",
    "w": "و",
    "x": "كس",
    "y": "ي",
    "z": "ز",
}


def transliterate_arabizi_token(token):
    if token == "":
        return token

    i = 0
    out = []
    while i < len(token):
        if i + 1 < len(token) and token[i].isdigit() and token[i + 1] == "'":
            pair = token[i : i + 2]
            out.append(ARABIZI_CHAR_MAP.get(pair, pair))
            i += 2
            continue

        matched = False
        for seq, arabic in ARABIZI_SEQ_MAP:
            if token[i : i + len(seq)] == seq:
                out.append(arabic)
                i += len(seq)
                matched = True
                break
        if matched:
            continue

        ch = token[i]
        if ch.isdigit():
            out.append(ARABIZI_CHAR_MAP.get(ch, ch))
        else:
            out.append(ARABIZI_CHAR_MAP.get(ch, ch))
        i += 1

    text = "".join(out)
    text = re.sub(r"ا{2,}", "ا", text)
    text = re.sub(r"و{2,}", "و", text)
    text = re.sub(r"ي{2,}", "ي", text)
    return text


def deterministic_baseline(text):
    text = normalize_arabizi(text)
    parts = re.split(r"(\s+)", text)
    out_parts = []
    for part in parts:
        if part.isspace() or part == "":
            out_parts.append(part)
            continue
        if re.fullmatch(r"[.,!?;:\"()\[\]{}\-_/\\+*&%$#@]+", part):
            out_parts.append(part)
            continue
        out_parts.append(transliterate_arabizi_token(part))
    baseline = "".join(out_parts)
    baseline = MULTISPACE_RE.sub(" ", baseline).strip()
    return normalize_arabic(baseline)


def build_vocab(texts):
    chars = sorted(set("".join(texts)))
    itos = [
        SPECIAL_TOKENS["PAD"],
        SPECIAL_TOKENS["BOS"],
        SPECIAL_TOKENS["EOS"],
        SPECIAL_TOKENS["UNK"],
    ] + chars
    stoi = {ch: idx for idx, ch in enumerate(itos)}
    return stoi, itos


def encode_text(text, stoi, add_bos=True, add_eos=True, max_len=None):
    ids = []
    if add_bos:
        ids.append(stoi[SPECIAL_TOKENS["BOS"]])
    unk = stoi[SPECIAL_TOKENS["UNK"]]
    ids.extend(stoi.get(ch, unk) for ch in text)
    if add_eos:
        ids.append(stoi[SPECIAL_TOKENS["EOS"]])
    if max_len is not None:
        if add_bos and add_eos:
            max_body = max(0, max_len - 2)
            ids = [ids[0]] + ids[1 : 1 + max_body] + [ids[-1]]
        else:
            ids = ids[:max_len]
    return ids


def decode_ids(ids, itos):
    bos_id = 1
    eos_id = 2
    pad_id = 0
    chars = []
    for idx in ids:
        if idx in (bos_id, pad_id):
            continue
        if idx == eos_id:
            break
        if 0 <= idx < len(itos):
            chars.append(itos[idx])
    return "".join(chars)


class CharDataset(Dataset):
    def __init__(self, df, src_stoi, tgt_stoi, max_src_len, max_tgt_len):
        self.src_texts = df["src_norm"].tolist()
        self.tgt_texts = df["tgt_norm"].tolist()
        self.src_stoi = src_stoi
        self.tgt_stoi = tgt_stoi
        self.max_src_len = max_src_len
        self.max_tgt_len = max_tgt_len

    def __len__(self):
        return len(self.src_texts)

    def __getitem__(self, idx):
        src_ids = encode_text(
            self.src_texts[idx], self.src_stoi, max_len=self.max_src_len
        )
        tgt_ids = encode_text(
            self.tgt_texts[idx], self.tgt_stoi, max_len=self.max_tgt_len
        )
        return {
            "src_ids": src_ids,
            "tgt_ids": tgt_ids,
            "src_len": len(src_ids),
            "tgt_len": len(tgt_ids),
        }


def make_collate_fn(pad_id):
    def collate_fn(batch):
        src_lens = [item["src_len"] for item in batch]
        tgt_lens = [item["tgt_len"] for item in batch]
        max_src = max(src_lens)
        max_tgt = max(tgt_lens)
        src_padded, tgt_padded = [], []
        for item in batch:
            src_padded.append(item["src_ids"] + [pad_id] * (max_src - item["src_len"]))
            tgt_padded.append(item["tgt_ids"] + [pad_id] * (max_tgt - item["tgt_len"]))
        return {
            "src": torch.tensor(src_padded, dtype=torch.long),
            "tgt": torch.tensor(tgt_padded, dtype=torch.long),
            "src_len": torch.tensor(src_lens, dtype=torch.long),
            "tgt_len": torch.tensor(tgt_lens, dtype=torch.long),
        }

    return collate_fn


class Encoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers, dropout, pad_id):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.rnn = nn.GRU(
            embed_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc_hidden = nn.Linear(hidden_dim * 2, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

    def forward(self, src, src_len):
        embedded = self.dropout(self.embedding(src))
        packed = pack_padded_sequence(
            embedded, src_len.cpu(), batch_first=True, enforce_sorted=False
        )
        outputs, hidden = self.rnn(packed)
        outputs, _ = pad_packed_sequence(
            outputs, batch_first=True, total_length=src.size(1)
        )
        batch_size = src.size(0)
        hidden = hidden.view(self.num_layers, 2, batch_size, self.hidden_dim)
        hidden = torch.cat([hidden[:, 0, :, :], hidden[:, 1, :, :]], dim=2)
        hidden = torch.tanh(self.fc_hidden(hidden))
        return outputs, hidden


class BahdanauAttention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.W_enc = nn.Linear(hidden_dim * 2, hidden_dim, bias=False)
        self.W_dec = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.V = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, decoder_hidden, encoder_outputs, mask):
        dec_proj = self.W_dec(decoder_hidden).unsqueeze(1)
        enc_proj = self.W_enc(encoder_outputs)
        energy = torch.tanh(dec_proj + enc_proj)
        scores = self.V(energy).squeeze(2)
        scores = scores.masked_fill(mask == 0, float("-inf"))
        weights = torch.softmax(scores, dim=1)
        context = torch.bmm(weights.unsqueeze(1), encoder_outputs).squeeze(1)
        return context, weights


class Decoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers, dropout, pad_id):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.attention = BahdanauAttention(hidden_dim)
        self.rnn = nn.GRU(
            embed_dim + hidden_dim * 2,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc_out = nn.Linear(hidden_dim * 3 + embed_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, tgt_token, hidden, encoder_outputs, mask):
        embedded = self.dropout(self.embedding(tgt_token.unsqueeze(1)))
        top_hidden = hidden[-1]
        context, attn_weights = self.attention(top_hidden, encoder_outputs, mask)
        rnn_input = torch.cat([embedded, context.unsqueeze(1)], dim=2)
        output, hidden = self.rnn(rnn_input, hidden)
        prediction = self.fc_out(
            torch.cat([output.squeeze(1), context, embedded.squeeze(1)], dim=1)
        )
        return prediction, hidden, attn_weights


class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, pad_id, bos_id, eos_id, device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.pad_id = pad_id
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.device = device

    def create_mask(self, src):
        return (src != self.pad_id).to(self.device)

    def forward(self, src, src_len, tgt, teacher_forcing_ratio=0.5):
        batch_size = src.size(0)
        tgt_len = tgt.size(1)
        vocab_size = self.decoder.fc_out.out_features
        outputs = torch.zeros(batch_size, tgt_len, vocab_size, device=self.device)
        encoder_outputs, hidden = self.encoder(src, src_len)
        mask = self.create_mask(src)
        dec_input = tgt[:, 0]
        for t in range(1, tgt_len):
            prediction, hidden, _ = self.decoder(
                dec_input, hidden, encoder_outputs, mask
            )
            outputs[:, t, :] = prediction
            use_teacher = random.random() < teacher_forcing_ratio
            dec_input = tgt[:, t] if use_teacher else prediction.argmax(dim=1)
        return outputs

    @torch.no_grad()
    def translate_beam(self, src, src_len, max_len, num_beams=5, length_penalty=0.7):
        encoder_outputs, hidden = self.encoder(src, src_len)
        mask = self.create_mask(src)
        beams = [(0.0, [self.bos_id], hidden)]
        completed = []
        for _ in range(max_len):
            candidates = []
            for score, tokens, hid in beams:
                if tokens[-1] == self.eos_id:
                    completed.append((score, tokens, hid))
                    continue
                dec_input = torch.tensor([tokens[-1]], device=self.device)
                prediction, new_hid, _ = self.decoder(
                    dec_input, hid, encoder_outputs, mask
                )
                log_probs = torch.log_softmax(prediction, dim=1).squeeze(0)
                top_scores, top_ids = log_probs.topk(num_beams)
                for k in range(num_beams):
                    new_score = score + top_scores[k].item()
                    new_tokens = tokens + [top_ids[k].item()]
                    candidates.append((new_score, new_tokens, new_hid))
            if not candidates:
                break
            candidates.sort(key=lambda x: x[0], reverse=True)
            beams = candidates[:num_beams]
            if len(completed) >= num_beams:
                break
        all_candidates = completed + beams
        if not all_candidates:
            return []

        def normalized_score(item):
            score, tokens, _ = item
            denom = max(1.0, (len(tokens) ** length_penalty))
            return score / denom

        all_candidates.sort(key=normalized_score, reverse=True)
        best_tokens = all_candidates[0][1]
        if best_tokens and best_tokens[0] == self.bos_id:
            best_tokens = best_tokens[1:]
        if best_tokens and best_tokens[-1] == self.eos_id:
            best_tokens = best_tokens[:-1]
        return best_tokens


def length_stats(series):
    lengths = series.astype(str).str.len().values
    return {
        "min": int(np.min(lengths)) if len(lengths) else 0,
        "p50": float(np.percentile(lengths, 50)) if len(lengths) else 0.0,
        "p90": float(np.percentile(lengths, 90)) if len(lengths) else 0.0,
        "p95": float(np.percentile(lengths, 95)) if len(lengths) else 0.0,
        "p99": float(np.percentile(lengths, 99)) if len(lengths) else 0.0,
        "max": int(np.max(lengths)) if len(lengths) else 0,
        "mean": float(np.mean(lengths)) if len(lengths) else 0.0,
    }


def choose_max_len(series, hard_cap):
    lengths = series.astype(str).str.len().values
    if len(lengths) == 0:
        return 32
    proposed = int(np.ceil(np.percentile(lengths, 99.5))) + 2
    return max(16, min(proposed, hard_cap))


def make_loader(df, src_stoi, tgt_stoi, max_src_len, max_tgt_len, batch_size, shuffle):
    pad_id = 0
    dataset = CharDataset(df, src_stoi, tgt_stoi, max_src_len, max_tgt_len)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        collate_fn=make_collate_fn(pad_id),
    )


def train_one_epoch(model, loader, optimizer, criterion, clip, teacher_forcing_ratio):
    model.train()
    total_loss = 0.0
    for batch in loader:
        src = batch["src"].to(DEVICE)
        tgt = batch["tgt"].to(DEVICE)
        src_len = batch["src_len"].to(DEVICE)
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=AMP_ENABLED):
            output = model(
                src, src_len, tgt, teacher_forcing_ratio=teacher_forcing_ratio
            )
            output = output[:, 1:, :].contiguous().view(-1, output.size(-1))
            target = tgt[:, 1:].contiguous().view(-1)
            loss = criterion(output, target)
        SCALER.scale(loss).backward()
        SCALER.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), clip)
        SCALER.step(optimizer)
        SCALER.update()
        total_loss += loss.item()
    return total_loss / max(len(loader), 1)


@torch.no_grad()
def evaluate_loss(model, loader, criterion):
    model.eval()
    total_loss = 0.0
    for batch in loader:
        src = batch["src"].to(DEVICE)
        tgt = batch["tgt"].to(DEVICE)
        src_len = batch["src_len"].to(DEVICE)
        with torch.cuda.amp.autocast(enabled=AMP_ENABLED):
            output = model(src, src_len, tgt, teacher_forcing_ratio=0.0)
            output = output[:, 1:, :].contiguous().view(-1, output.size(-1))
            target = tgt[:, 1:].contiguous().view(-1)
            loss = criterion(output, target)
        total_loss += loss.item()
    return total_loss / max(len(loader), 1)


def edit_distance(a, b):
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            temp = dp[j]
            if a[i - 1] == b[j - 1]:
                dp[j] = prev
            else:
                dp[j] = 1 + min(prev, dp[j], dp[j - 1])
            prev = temp
    return dp[n]


def build_eval_groups(df):
    grouped = []
    seen = set()
    tmp = defaultdict(list)
    raw_lookup = {}
    for _, row in df.iterrows():
        src = row["src_norm"]
        tgt = row["tgt_norm"]
        tmp[src].append(tgt)
        raw_lookup[src] = row["src_raw"]
    for src in sorted(tmp.keys()):
        refs = []
        local_seen = set()
        for ref in tmp[src]:
            if ref not in local_seen:
                refs.append(ref)
                local_seen.add(ref)
        key = (src, tuple(refs))
        if key in seen:
            continue
        seen.add(key)
        grouped.append({"src_norm": src, "src_raw": raw_lookup[src], "refs": refs})
    return grouped


def best_reference_metrics(pred, refs, chrf_metric):
    exact = 1.0 if pred in refs else 0.0
    best_cer = min(edit_distance(pred, ref) / max(len(ref), 1) for ref in refs)
    best_chrf = max(chrf_metric.sentence_score(pred, [ref]).score for ref in refs)
    return exact, best_cer, best_chrf


@torch.no_grad()
def model_predict(
    model, src_text, src_stoi, tgt_itos, max_src_len, max_tgt_len, num_beams
):
    src_ids = encode_text(src_text, src_stoi, max_len=max_src_len)
    src_tensor = torch.tensor([src_ids], dtype=torch.long, device=DEVICE)
    src_len_tensor = torch.tensor([len(src_ids)], dtype=torch.long, device=DEVICE)
    decode_max_len = min(max_tgt_len, max(12, int(len(src_text) * 1.6) + 10))
    pred_ids = model.translate_beam(
        src_tensor, src_len_tensor, max_len=decode_max_len, num_beams=num_beams
    )
    return decode_ids(pred_ids, tgt_itos)


def evaluate_predictions(eval_groups, predictor, chrf_metric):
    rows = []
    exact_total = 0.0
    cer_total = 0.0
    chrf_total = 0.0
    for item in eval_groups:
        src = item["src_norm"]
        pred = predictor(src)
        exact, cer, chrf = best_reference_metrics(pred, item["refs"], chrf_metric)
        exact_total += exact
        cer_total += cer
        chrf_total += chrf
        rows.append(
            {
                "src_raw": item["src_raw"],
                "src_norm": src,
                "references": " ||| ".join(item["refs"]),
                "prediction": pred,
                "exact_match_any_ref": exact,
                "best_cer": cer,
                "best_chrf": chrf,
                "num_references": len(item["refs"]),
            }
        )
    n = max(len(rows), 1)
    metrics = {
        "num_sources": len(rows),
        "exact_match_any_ref": exact_total / n,
        "cer": cer_total / n,
        "chrf": chrf_total / n,
        "multi_reference_sources": int(sum(r["num_references"] > 1 for r in rows)),
    }
    return metrics, pd.DataFrame(rows)


def print_metrics(title, metrics):
    print(f"\n{title}")
    print(f"  Sources evaluated:        {metrics['num_sources']}")
    print(f"  Multi-reference sources:  {metrics['multi_reference_sources']}")
    print(f"  Exact match (any ref):    {metrics['exact_match_any_ref']:.4f}")
    print(f"  CER:                      {metrics['cer']:.4f}")
    print(f"  ChrF:                     {metrics['chrf']:.4f}")


def save_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def top_char_counts(series, top_k=40):
    counter = Counter()
    for text in series:
        counter.update(text)
    return counter.most_common(top_k)


def load_and_prepare(data_path):
    df = pd.read_csv(data_path)
    if SRC_COLUMN not in df.columns or TGT_COLUMN not in df.columns:
        raise ValueError(
            f"Expected columns '{SRC_COLUMN}' and '{TGT_COLUMN}'. Found: {df.columns.tolist()}"
        )
    df = df[[SRC_COLUMN, TGT_COLUMN]].copy()
    df["src_raw"] = df[SRC_COLUMN].astype(str)
    df["tgt_raw"] = df[TGT_COLUMN].astype(str)

    # CHANGE START
    df["src_norm"] = df["src_raw"].apply(normalize_arabizi)
    df["tgt_norm"] = df["tgt_raw"].apply(normalize_arabic)
    # CHANGE END

    df = df[(df["src_norm"] != "") & (df["tgt_norm"] != "")].copy()
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["src_norm", "tgt_norm"]).reset_index(drop=True)

    # CHANGE START
    df["src_group"] = df["src_norm"].apply(make_src_group_key)
    # CHANGE END

    after_dedup = len(df)
    return df, before_dedup, after_dedup


def main():
    data_filename, data_path, base_output_dir, output_dir = resolve_paths()
    print("=" * 90)
    print("Arabizi -> Arabic transliteration training")
    print(
        "Character-level seq2seq with attention, grouped split, strong normalization, multi-reference evaluation"
    )
    print("=" * 90)
    print(f"Device:                 {DEVICE}")
    print(f"AMP enabled:            {AMP_ENABLED}")
    print(f"Input file:             {data_filename}")
    print(f"Data path:              {data_path}")
    print(f"Output dir:             {output_dir}")

    df, before_dedup, after_dedup = load_and_prepare(data_path)

    print("\nData summary")
    print(f"  Rows after cleaning:   {before_dedup}")
    print(f"  Rows after dedup:      {after_dedup}")
    print(f"  Unique sources:        {df['src_group'].nunique()}")
    src_ref_counts = df.groupby("src_group")["tgt_norm"].nunique()
    print(f"  Avg refs/source:       {src_ref_counts.mean():.3f}")
    print(f"  Multi-ref sources:     {(src_ref_counts > 1).sum()}")

    # CHANGE START
    train_df, val_df, test_df = grouped_stratified_split(
        df, TRAIN_RATIO, VAL_RATIO, TEST_RATIO, SEED
    )
    # CHANGE END

    print("\nSplit summary")
    for name, part in [("train", train_df), ("validation", val_df), ("test", test_df)]:
        unique_sources = part["src_group"].nunique()
        multi_ref_sources = (
            int((part.groupby("src_group")["tgt_norm"].nunique() > 1).sum())
            if len(part)
            else 0
        )
        print(
            f"  {name:10s} rows={len(part):5d} | unique_sources={unique_sources:5d} | multi_ref_sources={multi_ref_sources:4d}"
        )

    overlap_train_val = set(train_df["src_group"]).intersection(
        set(val_df["src_group"])
    )
    overlap_train_test = set(train_df["src_group"]).intersection(
        set(test_df["src_group"])
    )
    overlap_val_test = set(val_df["src_group"]).intersection(set(test_df["src_group"]))
    print("\nLeakage check")
    print(f"  train ∩ val source overlap:   {len(overlap_train_val)}")
    print(f"  train ∩ test source overlap:  {len(overlap_train_test)}")
    print(f"  val   ∩ test source overlap:  {len(overlap_val_test)}")

    # CHANGE START
    print_split_profile(train_df, "train")
    print_split_profile(val_df, "validation")
    print_split_profile(test_df, "test")
    # CHANGE END

    src_train_stats = length_stats(train_df["src_norm"])
    tgt_train_stats = length_stats(train_df["tgt_norm"])
    max_src_len = choose_max_len(train_df["src_norm"], HARD_MAX_SRC_LEN)
    max_tgt_len = choose_max_len(train_df["tgt_norm"], HARD_MAX_TGT_LEN)

    print("\nLength stats on training data")
    print(
        f"  Source chars: min={src_train_stats['min']} p50={src_train_stats['p50']:.1f} p95={src_train_stats['p95']:.1f} p99={src_train_stats['p99']:.1f} max={src_train_stats['max']}"
    )
    print(
        f"  Target chars: min={tgt_train_stats['min']} p50={tgt_train_stats['p50']:.1f} p95={tgt_train_stats['p95']:.1f} p99={tgt_train_stats['p99']:.1f} max={tgt_train_stats['max']}"
    )
    print(f"  Max source length used: {max_src_len}")
    print(f"  Max target length used: {max_tgt_len}")

    src_stoi, src_itos = build_vocab(train_df["src_norm"].tolist())
    tgt_stoi, tgt_itos = build_vocab(train_df["tgt_norm"].tolist())

    print("\nVocabulary")
    print(f"  Source vocab size:     {len(src_itos)}")
    print(f"  Target vocab size:     {len(tgt_itos)}")
    print(f"  Top source chars:      {top_char_counts(train_df['src_norm'])[:20]}")
    print(f"  Top target chars:      {top_char_counts(train_df['tgt_norm'])[:20]}")

    train_loader = make_loader(
        train_df, src_stoi, tgt_stoi, max_src_len, max_tgt_len, BATCH_SIZE, shuffle=True
    )
    val_loader = make_loader(
        val_df, src_stoi, tgt_stoi, max_src_len, max_tgt_len, BATCH_SIZE, shuffle=False
    )

    pad_id = 0
    bos_id = 1
    eos_id = 2
    encoder = Encoder(len(src_itos), EMBED_DIM, HIDDEN_DIM, NUM_LAYERS, DROPOUT, pad_id)
    decoder = Decoder(len(tgt_itos), EMBED_DIM, HIDDEN_DIM, NUM_LAYERS, DROPOUT, pad_id)
    model = Seq2Seq(encoder, decoder, pad_id, bos_id, eos_id, DEVICE).to(DEVICE)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("\nModel")
    print(f"  Architecture:          BiGRU encoder + Bahdanau attention + GRU decoder")
    print(f"  Embed dim:             {EMBED_DIM}")
    print(f"  Hidden dim:            {HIDDEN_DIM}")
    print(f"  Num layers:            {NUM_LAYERS}")
    print(f"  Dropout:               {DROPOUT}")
    print(f"  Total params:          {total_params:,}")
    print(f"  Trainable params:      {trainable_params:,}")

    optimizer = optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )
    criterion = nn.CrossEntropyLoss(ignore_index=pad_id)

    history = []
    best_val_loss = float("inf")
    patience_counter = 0
    best_model_path = os.path.join(output_dir, "best_model.pt")

    print("\nTraining")
    for epoch in range(1, NUM_EPOCHS + 1):
        decay = 1.0 - ((epoch - 1) / max(NUM_EPOCHS - 1, 1))
        tf_ratio = max(MIN_TEACHER_FORCING, TEACHER_FORCING_RATIO * decay)
        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, GRAD_CLIP, tf_ratio
        )
        val_loss = evaluate_loss(model, val_loader, criterion)
        scheduler.step(val_loss)
        lr = optimizer.param_groups[0]["lr"]
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "teacher_forcing_ratio": tf_ratio,
                "lr": lr,
            }
        )
        print(
            f"  Epoch {epoch:02d}/{NUM_EPOCHS} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | tf={tf_ratio:.3f} | lr={lr:.2e}"
        )
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), best_model_path)
            print("    Saved new best model")
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(
                    f"    Early stopping triggered after {PATIENCE} epochs without improvement"
                )
                break

    model.load_state_dict(torch.load(best_model_path, map_location=DEVICE))
    print(f"\nReloaded best model with val_loss={best_val_loss:.4f}")

    val_eval_groups = build_eval_groups(val_df)
    test_eval_groups = build_eval_groups(test_df)
    chrf_metric = CHRF(word_order=0)

    baseline_val_metrics, baseline_val_df = evaluate_predictions(
        val_eval_groups, deterministic_baseline, chrf_metric
    )
    model_val_metrics, model_val_df = evaluate_predictions(
        val_eval_groups,
        lambda src: model_predict(
            model, src, src_stoi, tgt_itos, max_src_len, max_tgt_len, NUM_BEAMS
        ),
        chrf_metric,
    )

    baseline_test_metrics, baseline_test_df = evaluate_predictions(
        test_eval_groups, deterministic_baseline, chrf_metric
    )
    model_test_metrics, model_test_df = evaluate_predictions(
        test_eval_groups,
        lambda src: model_predict(
            model, src, src_stoi, tgt_itos, max_src_len, max_tgt_len, NUM_BEAMS
        ),
        chrf_metric,
    )

    print_metrics("Validation baseline", baseline_val_metrics)
    print_metrics("Validation model", model_val_metrics)
    print_metrics("Test baseline", baseline_test_metrics)
    print_metrics("Test model", model_test_metrics)

    print("\nTest improvement over deterministic baseline")
    print(
        f"  Exact match delta:      {model_test_metrics['exact_match_any_ref'] - baseline_test_metrics['exact_match_any_ref']:.4f}"
    )
    print(
        f"  CER delta:              {model_test_metrics['cer'] - baseline_test_metrics['cer']:.4f}"
    )
    print(
        f"  ChrF delta:             {model_test_metrics['chrf'] - baseline_test_metrics['chrf']:.4f}"
    )

    compare_df = model_test_df.rename(
        columns={
            "prediction": "model_prediction",
            "exact_match_any_ref": "model_exact_match_any_ref",
            "best_cer": "model_best_cer",
            "best_chrf": "model_best_chrf",
        }
    ).merge(
        baseline_test_df[
            ["src_norm", "prediction", "exact_match_any_ref", "best_cer", "best_chrf"]
        ].rename(
            columns={
                "prediction": "baseline_prediction",
                "exact_match_any_ref": "baseline_exact_match_any_ref",
                "best_cer": "baseline_best_cer",
                "best_chrf": "baseline_best_chrf",
            }
        ),
        on="src_norm",
        how="left",
    )
    compare_df["cer_gain"] = (
        compare_df["baseline_best_cer"] - compare_df["model_best_cer"]
    )
    compare_df["chrf_gain"] = (
        compare_df["model_best_chrf"] - compare_df["baseline_best_chrf"]
    )

    print("\nSample test predictions")
    preview = compare_df.sort_values(
        ["cer_gain", "chrf_gain"], ascending=[False, False]
    ).head(12)
    for _, row in preview.iterrows():
        print("-" * 90)
        print(f"SRC:       {row['src_raw']}")
        print(f"REFS:      {row['references']}")
        print(f"BASELINE:  {row['baseline_prediction']}")
        print(f"MODEL:     {row['model_prediction']}")
        print(
            f"CER base/model:  {row['baseline_best_cer']:.4f} / {row['model_best_cer']:.4f}"
        )
        print(
            f"ChrF base/model: {row['baseline_best_chrf']:.2f} / {row['model_best_chrf']:.2f}"
        )

    print("\nManual inference")
    for text in DEFAULT_EXAMPLES:
        src = normalize_arabizi(text)
        baseline_pred = deterministic_baseline(src)
        model_pred = model_predict(
            model, src, src_stoi, tgt_itos, max_src_len, max_tgt_len, NUM_BEAMS
        )
        print("-" * 90)
        print(f"SRC:       {text}")
        print(f"SRC norm:  {src}")
        print(f"BASELINE:  {baseline_pred}")
        print(f"MODEL:     {model_pred}")

    history_df = pd.DataFrame(history)
    train_df.to_csv(os.path.join(output_dir, "train_split.csv"), index=False)
    val_df.to_csv(os.path.join(output_dir, "val_split.csv"), index=False)
    test_df.to_csv(os.path.join(output_dir, "test_split.csv"), index=False)
    history_df.to_csv(os.path.join(output_dir, "train_history.csv"), index=False)
    baseline_val_df.to_csv(
        os.path.join(output_dir, "val_baseline_predictions.csv"), index=False
    )
    model_val_df.to_csv(
        os.path.join(output_dir, "val_model_predictions.csv"), index=False
    )
    baseline_test_df.to_csv(
        os.path.join(output_dir, "test_baseline_predictions.csv"), index=False
    )
    model_test_df.to_csv(
        os.path.join(output_dir, "test_model_predictions.csv"), index=False
    )
    compare_df.to_csv(os.path.join(output_dir, "test_comparison.csv"), index=False)

    save_json(
        os.path.join(output_dir, "src_vocab.json"), {"itos": src_itos, "stoi": src_stoi}
    )
    save_json(
        os.path.join(output_dir, "tgt_vocab.json"), {"itos": tgt_itos, "stoi": tgt_stoi}
    )

    config = {
        "data_filename": data_filename,
        "src_column": SRC_COLUMN,
        "tgt_column": TGT_COLUMN,
        "seed": SEED,
        "device": str(DEVICE),
        "amp_enabled": AMP_ENABLED,
        "train_ratio": TRAIN_RATIO,
        "val_ratio": VAL_RATIO,
        "test_ratio": TEST_RATIO,
        "embed_dim": EMBED_DIM,
        "hidden_dim": HIDDEN_DIM,
        "num_layers": NUM_LAYERS,
        "dropout": DROPOUT,
        "batch_size": BATCH_SIZE,
        "num_epochs": NUM_EPOCHS,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "teacher_forcing_ratio": TEACHER_FORCING_RATIO,
        "min_teacher_forcing": MIN_TEACHER_FORCING,
        "grad_clip": GRAD_CLIP,
        "num_beams": NUM_BEAMS,
        "patience": PATIENCE,
        "max_src_len": max_src_len,
        "max_tgt_len": max_tgt_len,
        "special_tokens": SPECIAL_TOKENS,
        "rows_after_cleaning": before_dedup,
        "rows_after_dedup": after_dedup,
        "unique_sources": int(df["src_group"].nunique()),
        "src_train_length_stats": src_train_stats,
        "tgt_train_length_stats": tgt_train_stats,
        "best_val_loss": best_val_loss,
        "baseline_val_metrics": baseline_val_metrics,
        "model_val_metrics": model_val_metrics,
        "baseline_test_metrics": baseline_test_metrics,
        "model_test_metrics": model_test_metrics,
    }
    save_json(os.path.join(output_dir, "config.json"), config)

    results = {
        "baseline_val_metrics": baseline_val_metrics,
        "model_val_metrics": model_val_metrics,
        "baseline_test_metrics": baseline_test_metrics,
        "model_test_metrics": model_test_metrics,
        "test_deltas": {
            "exact_match_any_ref": model_test_metrics["exact_match_any_ref"]
            - baseline_test_metrics["exact_match_any_ref"],
            "cer": model_test_metrics["cer"] - baseline_test_metrics["cer"],
            "chrf": model_test_metrics["chrf"] - baseline_test_metrics["chrf"],
        },
    }
    save_json(os.path.join(output_dir, "results.json"), results)

    archive_base = os.path.join(base_output_dir, ARCHIVE_NAME)
    zip_path = shutil.make_archive(archive_base, "zip", output_dir)

    print("\nSaved artifacts")
    for name in sorted(os.listdir(output_dir)):
        size_kb = os.path.getsize(os.path.join(output_dir, name)) / 1024
        print(f"  {name:32s} {size_kb:10.1f} KB")
    print(f"\nZip saved to: {zip_path}")
    print("\nDone.")


if __name__ == "__main__":
    main()
