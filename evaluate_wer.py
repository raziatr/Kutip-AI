import argparse
import re
import jiwer


def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^\w\s-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def evaluate(ref_path: str, hyp_path: str):
    with open(ref_path, "r", encoding="utf-8") as f:
        ref_raw = " ".join(line.strip() for line in f if line.strip())
    with open(hyp_path, "r", encoding="utf-8") as f:
        hyp_raw = " ".join(line.strip() for line in f if line.strip())

    ref_norm = normalize_text(ref_raw)
    hyp_norm = normalize_text(hyp_raw)

    word_out = jiwer.process_words(ref_norm, hyp_norm)
    char_out = jiwer.process_characters(ref_norm, hyp_norm)

    S = word_out.substitutions
    D = word_out.deletions
    I = word_out.insertions
    H = word_out.hits
    N = H + S + D

    print("=" * 62)
    print("HASIL EVALUASI KUANTITATIF SPEECH RECOGNITION (BAB 5)")
    print("=" * 62)
    print(f"Total Kata Referensi (N) : {N}")
    print(f"Kata Benar / Hits (H)    : {H}")
    print(f"Substitutions (S)        : {S}")
    print(f"Deletions (D)            : {D}")
    print(f"Insertions (I)           : {I}")
    print(f"Word Error Rate (WER)    : {word_out.wer * 100:.2f}%")
    print(f"Character Error Rate     : {char_out.cer * 100:.2f}%")
    print("-" * 62)
    print("\nPERBANDINGAN KATA (SALIN KE TABEL ERROR ANALYSIS BAB 5):")
    print(jiwer.visualize_alignment(word_out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref", required=True, help="File teks naskah asli")
    parser.add_argument("--hyp", required=True, help="File teks hasil sistem")
    args = parser.parse_args()
    evaluate(args.ref, args.hyp)