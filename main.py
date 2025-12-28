import os
import time
import threading
import tkinter as tk
from tkinter import scrolledtext, messagebox
import scipy.io.wavfile
import winsound

os.environ['HF_HOME'] = 'I:/AI_Cache/huggingface'
os.environ['TORCH_HOME'] = 'I:/AI_Cache/torch'

from transformers import pipeline

class BarkApp:
    def __init__(self, root):
        self.root = root
        self.root.title("bark tts")
        self.root.geometry("500x450")
        
        self.synthesiser = None
        self.current_file = "generated_audio.wav"

        self.status_label = tk.Label(root, text="loading model", fg="red", font=("Arial", 10, "bold"))
        self.status_label.pack(pady=10)

        self.text_label = tk.Label(root, text="enter text")
        self.text_label.pack()
        
        self.text_area = scrolledtext.ScrolledText(root, width=50, height=10, font=("Arial", 10))
        self.text_area.insert(tk.INSERT, "hello test")
        self.text_area.pack(pady=5)

        self.generate_btn = tk.Button(root, text="generate", command=self.start_generation, state=tk.DISABLED, height=2, bg="#dddddd")
        self.generate_btn.pack(pady=10, fill=tk.X, padx=20)

        self.play_btn = tk.Button(root, text="play", command=self.play_audio, state=tk.DISABLED, height=2, bg="#90ee90")
        self.play_btn.pack(pady=5, fill=tk.X, padx=20)

        threading.Thread(target=self.load_model, daemon=True).start()

    def load_model(self):
        try:
            print("loading model")
            self.synthesiser = pipeline("text-to-speech", "suno/bark")
            
            self.root.after(0, lambda: self.status_label.config(text="model ready", fg="green"))
            self.root.after(0, lambda: self.generate_btn.config(state=tk.NORMAL))
            print("model ready")
        except Exception as e:
            self.root.after(0, lambda: self.status_label.config(text="error", fg="red"))
            print("error")

    def start_generation(self):
        text = self.text_area.get("1.0", tk.END).strip()
        if not text:
            messagebox.showwarning("warning", "no text")
            return

        self.generate_btn.config(state=tk.DISABLED, text="generating")
        self.play_btn.config(state=tk.DISABLED)
        self.status_label.config(text="generating", fg="blue")

        threading.Thread(target=self.generate_process, args=(text,), daemon=True).start()

    def generate_process(self, text):
        try:
            start_time = time.time()
            print("generating")
            
            speech = self.synthesiser(text, forward_params={"do_sample": True})
            
            scipy.io.wavfile.write(self.current_file, rate=speech["sampling_rate"], data=speech["audio"].squeeze())
            
            self.root.after(0, lambda: self.generation_success())
            
        except Exception as e:
            self.root.after(0, lambda: self.generation_error(str(e)))

    def generation_success(self):
        self.status_label.config(text="done", fg="green")
        self.generate_btn.config(state=tk.NORMAL, text="generate")
        self.play_btn.config(state=tk.NORMAL)
        print("done")

    def generation_error(self, error_msg):
        self.status_label.config(text="error", fg="red")
        self.generate_btn.config(state=tk.NORMAL, text="generate")
        messagebox.showerror("error", error_msg)
        print("error")

    def play_audio(self):
        if os.path.exists(self.current_file):
            print("playing")
            winsound.PlaySound(self.current_file, winsound.SND_FILENAME | winsound.SND_ASYNC)
        else:
            messagebox.showerror("error", "not found")

root = tk.Tk()
app = BarkApp(root)
root.mainloop()
