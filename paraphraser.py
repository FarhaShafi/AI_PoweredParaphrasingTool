import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import language_tool_python
import spacy
from nltk.translate.bleu_score import sentence_bleu
from rouge import Rouge
from sentence_transformers import SentenceTransformer, util

# Load models and tools

# Hugging Face T5 paraphrasing model
MODEL_NAME = "Vamsi/T5_Paraphrase_Paws"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

# Grammar checker
tool = language_tool_python.LanguageTool('en-US')

# SpaCy for fluency checks
nlp = spacy.load("en_core_web_sm")

# Sentence similarity model
sim_model = SentenceTransformer('all-MiniLM-L6-v2')

# Paraphrasing function
def paraphrase_text(text, num_return_sequences=1):
    """Generate paraphrased text using T5 model."""
    input_text = "paraphrase: " + text + " </s>"
    encoding = tokenizer(
    input_text,
    return_tensors="pt",
    padding=True,
    truncation=True
)
    input_ids, attention_mask = encoding["input_ids"], encoding["attention_mask"]

    outputs = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_length=256,
        num_beams=5,
        num_return_sequences=num_return_sequences,
        temperature=1.5
    )

    paraphrases = [tokenizer.decode(output, skip_special_tokens=True) for output in outputs]
    return paraphrases

# Grammar & Fluency Check
def grammar_check(text):
    """Correct grammar and spelling issues."""
    matches = tool.check(text)
    corrected = language_tool_python.utils.correct(text, matches)
    return corrected

def fluency_score(text):
    """Simple fluency check using SpaCy (sentence length, POS balance)."""
    doc = nlp(text)
    return len([sent for sent in doc.sents])  # number of sentences as proxy

# Evaluation Metrics
def evaluate(original, paraphrased):
    """Evaluate paraphrased text using BLEU, ROUGE, and semantic similarity."""
    bleu = sentence_bleu([original.split()], paraphrased.split())
    rouge = Rouge()
    rouge_scores = rouge.get_scores(paraphrased, original)[0]

    emb1 = sim_model.encode(original, convert_to_tensor=True)
    emb2 = sim_model.encode(paraphrased, convert_to_tensor=True)
    similarity = util.pytorch_cos_sim(emb1, emb2).item()

    return {
        "BLEU": bleu,
        "ROUGE": rouge_scores,
        "Semantic Similarity": similarity
    }

# Main Script
if __name__ == "__main__":
    text = input("Enter text to paraphrase: ")

    # Generate paraphrase
    paraphrases = paraphrase_text(text, num_return_sequences=1)
    paraphrased = paraphrases[0]

    # Grammar correction
    corrected = grammar_check(paraphrased)

    # Evaluation
    metrics = evaluate(text, corrected)

    # Output results
    print("\n--- Original Text ---")
    print(text)
    print("\n--- Paraphrased Text ---")
    print(corrected)
    print("\n--- Evaluation Metrics ---")
    for k, v in metrics.items():
        print(f"{k}: {v}")