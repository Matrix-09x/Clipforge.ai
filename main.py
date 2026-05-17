import yt_dlp 
import os 
import re
import ffmpeg
from groq import Groq
from sentence_transformers import SentenceTransformer 
import numpy as np
import cv2
import json

api_key = os.getenv("GROQ_API_KEY")

def sanitize_filename(filename):
    return re.sub(r'[<>:"//|?]', '_', filename)


def download_video(url):
    os.makedirs("Download", exist_ok=True)
    ydl_opts = {
        'outtmpl': 'Download/%(title)s [%(id)s].%(ext)s',
        'format': 'bestvideo+bestaudio/best'
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url)
        filename = ydl.prepare_filename(info)
        safe_filename = os.path.join("Download", sanitize_filename(os.path.basename(filename)))
        if filename != safe_filename:
            os.rename(filename, safe_filename)
        return safe_filename


def download_audio(video_path):
    os.makedirs("Audios", exist_ok=True)
    base_name = sanitize_filename(os.path.basename(video_path).replace(".mp4", ".wav"))
    audio_path = os.path.join("Audios", base_name)
    ffmpeg.input(video_path).output(
        audio_path, acodec="pcm_s16le", ar=16000, ac=1
    ).run(overwrite_output=True, quiet=True)
    return audio_path


def split_audio(audio_path):
    os.makedirs("Chunk_folder", exist_ok=True)
    probe = ffmpeg.probe(audio_path)
    duration = float(probe['format']['duration'])
    start_time = 0
    chunk_size = 480
    chunk_list = []
    i = 0
    while start_time < duration:
        i += 1
        chunk_filename = f"chunk_{i}.wav"
        end_time = min(start_time + chunk_size, duration)
        chunk_path = os.path.join("Chunk_folder", chunk_filename)
        ffmpeg.input(audio_path).output(
            chunk_path, ss=start_time, duration=end_time - start_time,
            acodec="pcm_s16le", ac=1, ar=16000
        ).run(overwrite_output=True)
        chunk_list.append((chunk_path, start_time))
        start_time += chunk_size
    return chunk_list


def audio_transcribe(chunk_list):
    client = Groq(api_key=api_key)
    transcribed_text = []
    for i in chunk_list:
        filename = i[0]
        with open(filename, "rb") as file:
            transcription = client.audio.transcriptions.create(
                file=(filename, file.read()),
                model="whisper-large-v3-turbo",
                response_format="verbose_json"
            )
        for x in transcription.words:
            transcribed_text.append({
                'word': x['word'],
                'start': x['start'] + i[1],
                'end': x['end'] + i[1]
            })
    return transcribed_text


def build_sentence(word_data, pause_threshold=0.8, min_word=5, max_word=25):
    current_sentence = ""
    sentences = []
    word_count = 0
    sentence_start = None
    for i, words in enumerate(word_data):
        word = words['word']
        start = words['start']
        end = words['end']

        if current_sentence == "":
            sentence_start = start

        current_sentence += word + ""
        word_count += 1

        if i == len(word_data) - 1:
            sentences.append({'sentence': current_sentence, 'start_time': sentence_start, 'end': end})
            break

        if i + 1 < len(word_data):
            next_word = word_data[i + 1]
            pause = next_word['start'] - end
        else:
            pause = None

        if pause is not None:
            if pause >= pause_threshold and word_count >= min_word:
                sentences.append({'sentence': current_sentence, 'start_time': sentence_start, 'end': end})
                current_sentence = ""
                word_count = 0
                sentence_start = None
                continue

        if word_count >= max_word:
            sentences.append({'sentence': current_sentence, 'start_time': sentence_start, 'end': end})
            current_sentence = ""
            word_count = 0
            sentence_start = None

    return sentences


def sentence_ranking(sentences):
    sentences_rank = []
    model = SentenceTransformer('all-MiniLM-L6-v2')
    important_text = "important crucial key main essential secret best powerful proven amazing learn guide tips method improve build achieve success growth wow insane"
    impword_embeddings = model.encode(important_text)

    for i in sentences:
        embeddings = model.encode(i['sentence'])
        similarity = (np.dot(embeddings, impword_embeddings)) / (np.linalg.norm(embeddings) * np.linalg.norm(impword_embeddings))
        sentences_rank.append({
            'sentence': i['sentence'],
            'similarity': similarity,
            'start_time': i['start_time'],
            'end': i['end']
        })

    return sentences_rank


def top3_sentence(sorted_sentence, n=3):
    return sorted(sorted_sentence, key=lambda x: x['similarity'], reverse=True)[:n]


def create_clips(video_path, clips, min_length=20, max_length=35):
    os.makedirs('output_clips', exist_ok=True)
    input_file = video_path
    clip_paths = []

    for i, clip in enumerate(clips):
        start = max(0, clip['start_time'] - 1)
        end = clip['end'] + 1
        duration = end - start

        if duration < min_length:
            extra = min_length - duration
            end = end + extra

        if duration > max_length:
            extra = duration - max_length
            end = end - extra

        duration = end - start
        output_file = f'clips{i+1}.mp4'
        final_clips = os.path.join('output_clips', output_file)
        ffmpeg.input(input_file, ss=start).output(
            final_clips, duration=duration, c='copy'
        ).run(overwrite_output=True)
        print(f"clips{i+1} saved")
        clip_paths.append(final_clips)

    return clip_paths


def get_face_center(final_clips):
    cap = cv2.VideoCapture(final_clips)
    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    frame_counter = 0
    face_center = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        main_face = 0
        if frame_counter % 5 == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.1, 4)
            check = False
            if len(faces) > 0:
                for x, y, w, h in faces:
                    area = w * h
                    if area > main_face:
                        main_face = area
                        largest_face_values = [x, y, w, h]
                        check = True
                if check:
                    center_x = largest_face_values[0] + (largest_face_values[2] / 2)
                    face_center.append(center_x)

        frame_counter += 1

    cap.release()

    if not face_center:
        return int(width / 2)

    return int(sum(face_center) / len(face_center))


def crop_vertical(video_path, output_path, face_center):
    cap = cv2.VideoCapture(video_path)
    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    cap.release()
    crop_height = height
    crop_width = height * 9 / 16
    crop_start_x = max(0, face_center - (crop_width / 2))
    crop_start_x = min(crop_start_x, width - crop_width)

    ffmpeg.input(video_path).output(
        output_path,
        vf=f"crop={crop_width}:{crop_height}:{crop_start_x}:0,scale=1080:1920",
        vcodec="libx264", acodec="aac"
    ).run(overwrite_output=True)
    return output_path


def create_caption(word_data, min_word=4, max_word=7, pause_threshold=0.5):
    current_sentence = ""
    caption_list = []
    word_count = 0

    for i, words in enumerate(word_data):
        word = words['word']
        start = words['start']
        end = words['end']

        if current_sentence == "":
            caption_start = start
 
        current_sentence += word + " "
        word_count += 1

        if i + 1 == len(word_data):
            caption_list.append({'caption': current_sentence, 'start': caption_start, 'end': end})
            break

        if i + 1 < len(word_data):
            next_word = word_data[i + 1]
            pause = next_word['start'] - end

        if word_count > max_word or (pause >= pause_threshold and word_count > min_word):
            caption_list.append({'caption': current_sentence, 'start': caption_start, 'end': end})
            current_sentence = ""
            word_count = 0

    return caption_list


def add_captions(top3, caption_list):
    cap = cv2.VideoCapture(top3)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    framesize = (int(width), int(height))
    frame_index = 0
    x = int(width / 2)
    y = int(80 / 100 * height)
    position = (x, y)
    font_path = cv2.FONT_HERSHEY_SIMPLEX
    scale = 1.5
    temp_path = "temp_no_audio.mp4"

    out = cv2.VideoWriter(temp_path, fourcc, fps, framesize)
    while cap.isOpened():
        caption = None
        ret, frame = cap.read()
        if not ret:
            break
        time = frame_index / fps

        for i in caption_list:
            if time >= i['start'] and time <= i['end']:
                caption = i['caption']
                break

        if caption:
            cv2.putText(frame, caption, position, font_path, scale, (0, 0, 0), 6, cv2.LINE_AA)
            cv2.putText(frame, caption, position, font_path, scale, (255, 255, 255), 2, cv2.LINE_AA)

        out.write(frame)
        frame_index += 1

    cap.release()
    out.release()
    cv2.destroyAllWindows()

    final_path = top3.replace(".mp4", "_captioned.mp4")
    ffmpeg.output(
        ffmpeg.input(temp_path).video,
        ffmpeg.input(top3).audio,
        final_path,
        vcodec="libx264",
        acodec="aac"
    ).run(overwrite_output=True, quiet=True)
    os.remove(temp_path)

    return final_path


def hook_score(text):
    client = Groq(api_key=api_key)
    results = []

    for i in text:
        prompt = f"""
You are a viral content expert.

Rate this hook out of 10.
Return ONLY JSON:
{{
  "score": <number>,
  "reason": "<short reason>",
  "rewrite": "<improved hook>"
}}

Hook: {i['sentence']}
"""
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}]
        )
        results.append(response.choices[0].message.content)

    return results


if __name__ == "__main__":

    url = input("Enter the url: ")

    video_path = download_video(url)

    audio_path = download_audio(video_path)

    chunk_list = split_audio(audio_path)

    word_data = audio_transcribe(chunk_list)

    sentences = build_sentence(word_data)

    ranked = sentence_ranking(sentences)

    top3 = top3_sentence(ranked)

    hook_results = hook_score(top3)
    for r in hook_results:
        print(r)

    clip_paths = create_clips(video_path, clips=top3)

    for i, clip_path in enumerate(clip_paths):
        print(f"Processing clip {i+1}...")

        clip_start = max(0, top3[i]['start_time'] - 1)
        clip_end = top3[i]['end'] + 1

        clip_words = [
            {
                "word": w["word"],
                "start": w["start"] - clip_start,
                "end": w["end"] - clip_start
            }
            for w in word_data
            if clip_start <= w["start"] <= clip_end
        ]

        face_center = get_face_center(clip_path)

        vertical_path = f"output_clips/vertical_{i+1}.mp4"
        crop_vertical(clip_path, vertical_path, face_center)

        caption_list = create_caption(clip_words)

        final_video = add_captions(vertical_path, caption_list)
        print(f"✅ Done: {final_video}")
