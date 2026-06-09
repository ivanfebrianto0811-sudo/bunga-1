"""
🌸 Flower Detector AI - CLIP Zero-Shot Edition
Mendeteksi 102+ jenis bunga menggunakan OpenAI CLIP.
"""

import os
import gradio as gr
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import torch

# ============================================================
# 102 Nama Bunga (Oxford Flowers 102)
# ============================================================
FLOWER_CLASSES = [
    "pink primrose flower", "hard leaved pocket orchid flower", "canterbury bells flower",
    "sweet pea flower", "english marigold flower", "tiger lily flower", "moon orchid flower",
    "bird of paradise flower", "monkshood flower", "globe thistle flower", "snapdragon flower",
    "colts foot flower", "king protea flower", "spear thistle flower", "yellow iris flower",
    "globe flower flower", "purple coneflower flower", "peruvian lily flower", "balloon flower flower",
    "giant white arum lily flower", "fire lily flower", "pincushion flower flower", "fritillary flower",
    "red ginger flower", "grape hyacinth flower", "corn poppy flower", "prince of wales feathers flower",
    "stemless gentian flower", "artichoke flower", "sweet william flower", "carnation flower",
    "garden phlox flower", "love in the mist flower", "mexican aster flower", "alpine sea holly flower",
    "ruby lipped cattleya orchid flower", "cape flower flower", "great masterwort flower", "siam tulip flower",
    "lenten rose flower", "barbeton daisy flower", "daffodil flower", "sword lily flower", "poinsettia flower",
    "bolero deep blue flower", "wallflower flower", "marigold flower", "buttercup flower", "oxeye daisy flower",
    "common dandelion flower", "petunia flower", "wild pansy flower", "primula flower", "sunflower flower",
    "pelargonium flower", "bishop of llandaff dahlia flower", "gaura flower", "geranium flower",
    "orange dahlia flower", "pink yellow dahlia flower", "cautleya spicata flower",
    "japanese anemone flower", "black eyed susan flower", "silverbush flower",
    "californian poppy flower", "osteospermum flower", "spring crocus flower", "bearded iris flower",
    "windflower flower", "tree poppy flower", "gazania flower", "azalea flower", "water lily flower",
    "rose flower", "thorn apple flower", "morning glory flower", "passion flower flower",
    "lotus flower", "toad lily flower", "anthurium flower", "frangipani flower", "clematis flower",
    "hibiscus flower", "columbine flower", "desert rose flower", "tree mallow flower",
    "magnolia flower", "cyclamen flower", "watercress flower", "canna lily flower",
    "hippeastrum flower", "bee balm flower", "ball moss flower", "foxglove flower",
    "bougainvillea flower", "camellia flower", "mallow flower", "mexican petunia flower",
    "bromelia flower", "blanket flower flower", "trumpet creeper flower", "blackberry lily flower",
    "common tulip flower", "wild rose flower", "red hot poker flower",
]
INDONESIAN_NAMES = [
    "Primrose merah muda", "Anggrek kantong daun keras", "Bunga lonceng Canterbury",
    "Kacang manis", "Marigold Inggris", "Lili harimau", "Anggrek bulan",
    "Bunga surga burung", "Bunga monkshood", "Duri bola", "Bunga mulut naga",
    "Bunga coltsfoot", "Protea raja", "Duri tombak", "Iris kuning",
    "Bunga globe", "Bunga kon", "Lili Peru", "Bunga balon",
    "Lili arum putih raksasa", "Lili api", "Bantalan jarum", "Bunga fritillary",
    "Jahe merah", "Anggrek anggur", "Poppy jagung", "Bulu Pangeran Wales",
    "Gentian tanpa batang", "Artichoke", "William manis", "Anyelir",
    "Phlox taman", "Cinta dalam kabut", "Aster Meksiko", "Aster laut alpina",
    "Anggrek cattleya bibir ruby", "Bunga Cape", "Masterwort besar", "Tulip Siam",
    "Mawar Prapaskah", "Daisy Barbeton", "Daffodil", "Lili pedang", "Poinsettia",
    "Bolero biru tua", "Wallflower", "Marigold", "Buttercup", "Daisy oxeye",
    "Dandelion", "Petunia", "Pansy liar", "Primula", "Matahari",
    "Pelargonium", "Dahlia Bishop of Llandaff", "Gaura", "Geranium",
    "Dahlia oranye", "Dahlia merah muda kuning", "Cautleya spicata",
    "Anemon Jepang", "Susan mata hitam", "Semak perak",
    "Poppy California", "Osteospermum", "Krokus musim semi", "Iris berjanggut",
    "Anemone", "Poppy pohon", "Gazania", "Azalea", "Teratai",
    "Mawar", "Tembakau berduri", "Bunga pagi", "Markisa",
    "Teratai", "Lili kodok", "Anthurium", "Kamboja", "Clematis",
    "Sepatu", "Columbine", "Mawar gurun", "Bunga mallows pohon",
    "Magnolia", "Siklamen", "Selada air", "Canna",
    "Hippeastrum", "Balsem lebah", "Lumut bola", "Foxglove",
    "Bougainvillea", "Kamelia", "Mallow", "Petunia Meksiko",
    "Bromelia", "Bunga selimut", "Bunga terompet", "Lili blackberry",
    "Tulip biasa", "Mawar liar", "Bunga poker merah panas",
]

# ============================================================
# Load CLIP
# ============================================================
MODEL_ID = "openai/clip-vit-base-patch32"
print(f"Loading {MODEL_ID}...")
model = CLIPModel.from_pretrained(MODEL_ID)
processor = CLIPProcessor.from_pretrained(MODEL_ID)


def extract_tensor(output):
    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "pooler_output") and output.pooler_output is not None:
        return output.pooler_output
    if hasattr(output, "last_hidden_state") and output.last_hidden_state is not None:
        return output.last_hidden_state[:, 0]
    raise ValueError("Unable to extract tensor from model output")

# Precompute text embeddings
@torch.no_grad()
def get_text_embeddings():
    all_emb = []
    bs = 32
    for i in range(0, len(FLOWER_CLASSES), bs):
        batch = FLOWER_CLASSES[i:i+bs]
        inp = processor(text=batch, return_tensors="pt", padding=True, truncation=True)
        emb = extract_tensor(model.get_text_features(**inp))
        emb = emb / emb.norm(dim=-1, keepdim=True)
        all_emb.append(emb)
    return torch.cat(all_emb, dim=0)

text_embeddings = get_text_embeddings()
print(f"✅ Ready! {len(text_embeddings)} flower classes embedded.")

# ============================================================
# Predict
# ============================================================
@torch.no_grad()
def predict_flower(image):
    if image is None:
        return "### ⚠️ Upload gambar dulu!", "", {}, "", "📸 Upload foto bunga"

    if image.mode != "RGB":
        image = image.convert("RGB")

    img_inp = processor(images=image, return_tensors="pt")
    img_emb = extract_tensor(model.get_image_features(**img_inp))
    img_emb = img_emb / img_emb.norm(dim=-1, keepdim=True)

    sim = (img_emb @ text_embeddings.T).squeeze(0)
    probs = torch.softmax(sim * 100, dim=-1)

    top5v, top5i = torch.topk(probs, 5)
    preds = [(INDONESIAN_NAMES[idx.item()], v.item()*100) for v, idx in zip(top5v, top5i)]

    top_label, top_conf = preds[0]
    lbl = f"## 🌸 **{top_label.title()}**"
    conf = f"### 🎯 Confidence: **{top_conf:.1f}%**"
    top5 = {n: c for n, c in preds}

    if top_conf >= 80:
        extra = "✨ **Sangat yakin!**"
    elif top_conf >= 60:
        extra = "👍 **Cukup yakin.**"
    elif top_conf >= 40:
        extra = "🤔 **Kurang yakin.** Coba foto lebih jelas."
    else:
        extra = "📸 **Confidence rendah.** Pastikan foto close-up."

    if len(preds) > 1:
        gap = top_conf - preds[1][1]
        if gap > 15:
            extra += f"\n\n🔒 Gap **{gap:.1f}%** — hasil solid!"

    return lbl, conf, top5, "", extra

# ============================================================
# UI
# ============================================================
with gr.Blocks(title="🌸 Flower Detector AI", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🌸 Flower Detector AI")
    gr.Markdown("*Upload foto bunga — AI deteksi jenisnya pakai CLIP!* 🧠⚡")

    with gr.Row():
        with gr.Column(scale=1):
            inp = gr.Image(
                type="pil",
                sources=["upload", "webcam", "clipboard"],
                webcam_options={"label": "📷 Buka Kamera"},
                placeholder="Klik ikon kamera untuk ambil foto bunga",
                label="📸 Upload, Ambil Foto, atau Paste Foto Bunga",
                height=380,
            )
            btn = gr.Button("🔍 Deteksi Bunga!", variant="primary", size="lg")
        with gr.Column(scale=1):
            out_lbl = gr.Markdown("### 🌿 Hasil...")
            out_conf = gr.Markdown("")
            out_extra = gr.Markdown("")
            out_info = gr.Markdown("")
            out_top5 = gr.Label(label="🏆 Top 5 Prediksi", num_top_classes=5)

    btn.click(fn=predict_flower, inputs=[inp], outputs=[out_lbl, out_conf, out_top5, out_info, out_extra])

    gr.Markdown("""
    ---
    ### 💡 Tips: Foto close-up, pencahayaan bagus, 1 bunga per foto.
    ### 🌺 Bisa deteksi: Rose, Sunflower, Tulip, Orchid, Lily, Hibiscus, Lotus, Daisy, Dandelion, Daffodil, Camellia, Iris, Poppy, Dahlia, dll (102 jenis)!
    """)

app = demo
application = demo
handler = demo

if __name__ == "__main__":
    start_port = int(os.environ.get("GRADIO_SERVER_PORT", 7860))
    for port in (start_port, start_port + 1):
        try:
            demo.launch(server_name="127.0.0.1", server_port=port, share=False)
            break
        except OSError as e:
            print(f"Port {port} unavailable: {e}")
            if port != start_port + 1:
                print(f"Retrying with port {port + 1}...")
            else:
                raise