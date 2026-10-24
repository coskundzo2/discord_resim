import os
import io
import logging
import discord
import cv2
import numpy as np
import discord.ext.commands as commands
from dotenv import load_dotenv
#vkjnjvnbjvfn
#kvnbkjvfnb vn mjnnjb
load_dotenv()

DISCORD_TOKEN = os.getenv("DISCORD_TOKEN")
COMMAND_PREFIX = os.getenv("COMMAND_PREFIX", "!")
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", 0.5))
NMS_THRESHOLD = float(os.getenv("NMS_THRESHOLD", 0.4))
INPUT_SIZE = int(os.getenv("YOLO_INPUT_SIZE", 416))
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_dir = os.getenv("MODEL_DIR", os.path.join(BASE_DIR, "model"))
cfg_path = os.path.join(model_dir, "yolov3.cfg")
weights_path = os.path.join(model_dir, "yolov3.weights")
names_path = os.path.join(model_dir, "coco.names")

AUTO_DETECT_ON_ATTACHMENT = os.getenv("AUTO_DETECT", "True").lower() == "true"


logging.basicConfig(level=logging.INFO)
log=logging.getLogger(__name__)

def load_yolo_model():
    for path, name in [(cfg_path, "yolov3.cfg"), (weights_path, "yolov3.weights"), (names_path, "coco.names")]:
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"'{name}' bulunamadı: {path}\n"
                f"Lütfen README.md'deki adımları izleyerek model dosyalarını 'model/' klasörüne indirin."
            )

    # Yol içinde Türkçe/aksanlı karakter (ör. "Masaüstü") olduğunda OpenCV'nin
    # kendi dosya açma mekanizması path'i bozuk okuyabiliyor; bu yüzden dosyaları
    # Python ile (Unicode yolları sorunsuz destekler) byte olarak okuyup
    # OpenCV'ye path yerine buffer olarak veriyoruz.
    with open(cfg_path, "rb") as f:
        cfg_buffer = np.frombuffer(f.read(), dtype=np.uint8)
    with open(weights_path, "rb") as f:
        weights_buffer = np.frombuffer(f.read(), dtype=np.uint8)
    net = cv2.dnn.readNetFromDarknet(cfg_buffer, weights_buffer)
    # CPU kullanımı (GPU/CUDA varsa DNN_BACKEND_CUDA / DNN_TARGET_CUDA olarak değiştirilebilir)
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    with open(names_path, "r", encoding="utf-8") as f:
        classes = [line.strip() for line in f.readlines() if line.strip()]

    layer_names = net.getLayerNames()
    unconnected = net.getUnconnectedOutLayers()
    # OpenCV sürümüne göre unconnected 1D ya da 2D array olabilir
    if hasattr(unconnected, "flatten"):
        unconnected = unconnected.flatten()
    output_layers = [layer_names[i - 1] for i in unconnected]

    return net, classes, output_layers


try:
    net, classes, output_layers = load_yolo_model()
    np.random.seed(42)
    colors = np.random.randint(0, 255, size=(len(classes), 3), dtype="uint8")
    log.info(f"YOLOv3 modeli yüklendi. {len(classes)} sınıf bulundu.")
except FileNotFoundError as e:
    net = None
    classes, output_layers, colors = [], [], []
    log.warning(str(e))


def detect_objects(image_bytes: bytes):
    """
    image_bytes: orijinal resmin ham byte içeriği
    Dönüş: (islenmis_resim_bytes, tespit_listesi)
      tespit_listesi: [{"label": str, "confidence": float}, ...]
    """
    if net is None:
        raise RuntimeError(
            "YOLOv3 model dosyaları yüklenemedi. 'model/' klasörünü kontrol edin."
        )

    file_bytes = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Resim okunamadı, dosya bozuk veya desteklenmeyen bir format olabilir.")

    height, width = img.shape[:2]

    blob = cv2.dnn.blobFromImage(
        img, 1 / 255.0, (INPUT_SIZE, INPUT_SIZE), swapRB=True, crop=False
    )
    net.setInput(blob)
    layer_outputs = net.forward(output_layers)

    boxes, confidences, class_ids = [], [], []

    for output in layer_outputs:
        for detection in output:
            scores = detection[5:]
            class_id = int(np.argmax(scores))
            confidence = float(scores[class_id])
            if confidence > CONFIDENCE_THRESHOLD:
                center_x = int(detection[0] * width)
                center_y = int(detection[1] * height)
                w = int(detection[2] * width)
                h = int(detection[3] * height)
                x = int(center_x - w / 2)
                y = int(center_y - h / 2)

                boxes.append([x, y, w, h])
                confidences.append(confidence)
                class_ids.append(class_id)

    indices = cv2.dnn.NMSBoxes(boxes, confidences, CONFIDENCE_THRESHOLD, NMS_THRESHOLD)

    detections = []
    if len(indices) > 0:
        for i in np.array(indices).flatten():
            x, y, w, h = boxes[i]
            label = classes[class_ids[i]]
            confidence = confidences[i]
            color = [int(c) for c in colors[class_ids[i]]]

            cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
            text = f"{label} {confidence * 100:.1f}%"
            (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(img, (x, max(0, y - text_h - 8)), (x + text_w + 4, y), color, -1)
            cv2.putText(
                img, text, (x + 2, max(12, y - 5)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
            )

            detections.append({"label": label, "confidence": confidence})

    success, encoded = cv2.imencode(".jpg", img)
    if not success:
        raise RuntimeError("İşlenmiş resim encode edilemedi.")

    return encoded.tobytes(), detections



intents = discord.Intents.default()
intents.message_content = True

bot = commands.Bot(command_prefix=COMMAND_PREFIX, intents=intents)

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")


def summarize_detections(detections):
    if not detections:
        return "Resimde tanıdığım bir nesne bulamadım. 🤔"
    counts = {}
    for d in detections:
        counts[d["label"]] = counts.get(d["label"], 0) + 1
    lines = [f"- **{label}**: {count} adet" for label, count in sorted(counts.items())]
    return "🔎 **Tespit edilen nesneler:**\n" + "\n".join(lines)


async def process_attachment(channel, attachment: discord.Attachment, reply_to: discord.Message = None):
    if net is None:
        msg = (
            "⚠️ YOLOv3 model dosyaları bulunamadı. Lütfen `model/` klasörüne "
            "`yolov3.cfg`, `yolov3.weights` ve `coco.names` dosyalarını ekleyin "
            "(README.md içinde indirme linkleri var)."
        )
        if reply_to:
            await reply_to.reply(msg)
        else:
            await channel.send(msg)
        return

    async with channel.typing():
        try:
            image_bytes = await attachment.read()
            processed_bytes, detections = detect_objects(image_bytes)

            file = discord.File(io.BytesIO(processed_bytes), filename="tespit_sonucu.jpg")
            content = summarize_detections(detections)

            if reply_to:
                await reply_to.reply(content=content, file=file)
            else:
                await channel.send(content=content, file=file)

        except Exception as e:
            log.exception("Resim işlenirken hata oluştu")
            error_msg = f"❌ Resim işlenirken bir hata oluştu: `{e}`"
            if reply_to:
                await reply_to.reply(error_msg)
            else:
                await channel.send(error_msg)


@bot.event
async def on_ready():
    log.info(f"{bot.user} olarak giriş yapıldı. Botu resim eklenmiş kanala davet edip resim atabilirsiniz.")


@bot.event
async def on_message(message: discord.Message):
    # Botun kendi mesajlarını yok say
    if message.author.bot:
        return

    # Komutları da işlemeye devam et (!yolo gibi)
    await bot.process_commands(message)

    # Otomatik mod: mesajda resim eki varsa direkt işle
    if AUTO_DETECT_ON_ATTACHMENT and message.attachments:
        for attachment in message.attachments:
            if attachment.filename.lower().endswith(IMAGE_EXTENSIONS):
                await process_attachment(message.channel, attachment)
                break  # bir mesajdaki ilk resmi işle


@bot.command(name="yolo")
async def yolo_command(ctx: commands.Context):
    """
    Kullanım: Bir resme sağ tık > Reply (yanıtla) yapıp mesaj kutusuna !yolo yazın.
    Ya da direkt resmi mesajla birlikte "!yolo" yazarak gönderin.
    """
    attachment = None

    # 1) Komutla birlikte resim gönderildiyse
    if ctx.message.attachments:
        attachment = ctx.message.attachments[0]

    # 2) Bir mesaja reply yapılıp o mesajda resim varsa
    elif ctx.message.reference:
        try:
            replied = await ctx.channel.fetch_message(ctx.message.reference.message_id)
            if replied.attachments:
                attachment = replied.attachments[0]
        except discord.NotFound:
            pass

    if attachment is None or not attachment.filename.lower().endswith(IMAGE_EXTENSIONS):
        await ctx.reply("Lütfen bir resim ekleyin ya da resimli bir mesajı yanıtlayarak `!yolo` yazın.")
        return

    await process_attachment(ctx.channel, attachment, reply_to=ctx.message)


@bot.command(name="yardim")
async def help_command(ctx: commands.Context):
    text = (
        "**YOLOv3 Nesne Tespit Botu**\n"
        f"- Bir kanala resim attığınızda otomatik olarak tespit yapılır "
        f"(bu özellik AUTO_DETECT={'açık' if AUTO_DETECT_ON_ATTACHMENT else 'kapalı'}).\n"
        f"- Ya da `{COMMAND_PREFIX}yolo` komutunu resimle birlikte gönderin, "
        f"ya da resimli bir mesaja reply yapıp `{COMMAND_PREFIX}yolo` yazın."
    )
    await ctx.reply(text)


if __name__ == "__main__":
    if not DISCORD_TOKEN:
        raise SystemExit(
            "DISCORD_TOKEN bulunamadı. Lütfen .env dosyasına DISCORD_TOKEN ekleyin "
            "(.env.example dosyasına bakabilirsiniz)."
        )
    bot.run(DISCORD_TOKEN)




