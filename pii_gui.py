import os
import tkinter as tk
from tkinter import filedialog, messagebox
import ttkbootstrap as tb
from ttkbootstrap.constants import *
from PIL import Image, ImageTk
try:
    import pymupdf as fitz
except ImportError:
    import fitz  # older PyMuPDF
from docx import Document
from PII_2 import redact_pdf_file, redact_text_file, redact_image_file
import threading

class PiiRedactorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("PII Redactor")
        self.root.state('zoomed')
        self.input_path = None
        self.filetype = None
        self.frame = tb.Frame(self.root)
        self.frame.pack(fill='both', expand=True)
        self.show_splash_screen()

    def show_splash_screen(self):
        splash = tk.Toplevel(self.root)
        splash.overrideredirect(True)
        splash.geometry(f"{self.root.winfo_screenwidth()}x{self.root.winfo_screenheight()}+0+0")
        splash.configure(bg='white')

        logo = tk.Label(splash, text="🔒 PII Redactor", font=("Times New Roman", 40, "bold"), bg="white")
        logo.place(relx=0.5, rely=0.5, anchor="center")

        splash.after(1000, lambda: [splash.destroy(), self.init_home()])  # Show for 1 second

    def clear_frame(self):
        for widget in self.frame.winfo_children():
            widget.destroy()

    def init_home(self):
        self.clear_frame()

        container = tb.Frame(self.frame)
        container.place(relx=0.5, rely=0.5, anchor="center")

        tb.Label(container, text="PII Redaction Tool", font=("Times New Roman", 40, "bold")).pack(pady=40)
        tb.Button(
            container,
            text="🚀 Launch Tool",
            bootstyle="Primary",
            command=self.select_input_type,
            width=100,
            padding=(20, 15),
            style="TButton"
        ).pack(pady=80)

    def select_input_type(self):
        self.clear_frame()

        container = tb.Frame(self.frame)
        container.place(relx=0.5, rely=0.5, anchor="center")

        tb.Label(container, text="Select File to Secure", font=("Times New Roman", 20, "bold")).pack(pady=30)

        file_options = [("PDF", "📄"), ("Text", "📝"), ("Image", "🖼️")]
        for ftype, emoji in file_options:
            tb.Button(
                container,
                text=f"{emoji} {ftype}",
                width=40,
                padding=(20, 15),
                style="TButton",
                command=lambda t=ftype.lower(): self.load_file(t),
                bootstyle="primary"
            ).pack(pady=15)

        tb.Button(
            container,
            text="🔙 Back",
            bootstyle="secondary",
            command=self.init_home,
            width=40,
            padding=(20, 15),
            style="TButton"
        ).pack(pady=30)

    def load_file(self, filetype):
        self.filetype = filetype
        file_path = filedialog.askopenfilename(title="Select a file", filetypes=self.get_filetypes(filetype))
        if not file_path:
            return
        self.input_path = file_path
        self.preview_file()

    def preview_file(self):
        self.clear_frame()

        tb.Label(self.frame, text="Document Glimpse", font=("Times New Roman", 20, "bold")).pack(pady=10)
        preview_box = tk.Text(self.frame, height=20, wrap="word", font=("Times New Roman", 12))
        preview_box.pack(padx=10, pady=10, fill='both', expand=True)

        try:
            if self.filetype == "pdf":
                with fitz.open(self.input_path) as doc:
                    first = doc[0].get_text() if doc.page_count > 0 else ""
                preview_box.insert("1.0", first.strip() or "No text layer on page 1 (scanned?). It will be OCR'd when you secure it.")
            elif self.filetype == "text":
                if self.input_path.endswith(".docx"):
                    doc = Document(self.input_path)
                    full_text = "\n".join([p.text for p in doc.paragraphs])
                    preview_box.insert("1.0", full_text)
                else:
                    with open(self.input_path, "r", encoding="utf-8", errors="ignore") as f:
                        preview_box.insert("1.0", f.read())
            elif self.filetype == "image":
                image = Image.open(self.input_path)
                image.thumbnail((1000, 700))
                img = ImageTk.PhotoImage(image)
                img_label = tb.Label(self.frame, image=img)
                img_label.image = img
                img_label.pack(pady=10)
                preview_box.pack_forget()
        except Exception as e:
            preview_box.insert("1.0", f"Error loading file: {e}")

        if self.filetype != "image":
            tb.Label(self.frame, text="🔍 Zoom:", font=("Times New Roman", 12)).pack()
            zoom_slider = tb.Scale(
                self.frame, from_=8, to=30, orient="horizontal",
                command=lambda val: preview_box.config(font=("Times New Roman", int(float(val))))
            )
            zoom_slider.set(12)
            zoom_slider.pack(pady=5)

        tb.Button(self.frame, text="🛡️ Secure It", bootstyle="success", width=20, padding=(10, 5),
                  style="TButton", command=lambda: self.redact_file(self.filetype)).pack(pady=15)

        tb.Button(self.frame, text="🔄 Browse Again", bootstyle="info", width=20, padding=(10, 5),
                  style="TButton", command=self.upload_again).pack(pady=10)

        tb.Button(self.frame, text="🏠 Home", bootstyle="secondary", width=20, padding=(10, 5),
                  style="TButton", command=self.init_home).pack(pady=10)

    def upload_again(self):
        file_path = filedialog.askopenfilename(title="Select a new file", filetypes=self.get_filetypes(self.filetype))
        if not file_path:
            return
        self.input_path = file_path
        self.preview_file()

    def get_filetypes(self, filetype):
        types = {
            "pdf": [("PDF files", "*.pdf")],
            "text": [("Text files", "*.txt"), ("Word files", "*.docx")],
            "image": [("Image files", "*.png;*.jpg;*.jpeg")]
        }
        return types.get(filetype, [])

    def redact_file(self, filetype):
        ext = os.path.splitext(self.input_path)[1]
        base = os.path.splitext(os.path.basename(self.input_path))[0]
        output_path = filedialog.asksaveasfilename(
            defaultextension=ext,
            initialfile=f"{base}_redacted{ext}",
            title="Save Secured File As",
            filetypes=[(f"{ext} file", f"*{ext}")]
        )
        if not output_path:
            return
        if os.path.abspath(output_path) == os.path.abspath(self.input_path):
            messagebox.showerror("❌ Error", "Choose a different file name. Overwriting the original is not allowed.")
            return

        self.show_loader("Securing... Please wait.")

        # Tkinter is not thread-safe: the worker thread only does the
        # redaction, and every UI update is handed back with root.after().
        def process():
            try:
                if filetype == "pdf":
                    report = redact_pdf_file(self.input_path, output_path)
                elif filetype == "text":
                    report = redact_text_file(self.input_path, output_path)
                else:
                    report = redact_image_file(self.input_path, output_path)
                self.root.after(0, self.on_redact_done, output_path, report, None)
            except Exception as e:
                self.root.after(0, self.on_redact_done, output_path, None, e)

        threading.Thread(target=process, daemon=True).start()

    def on_redact_done(self, output_path, report, error):
        self.hide_loader()
        if error is not None:
            messagebox.showerror("❌ Error", f"Securing failed. Do not use the output file.\n\n{error}")
            return
        msg = f"Secured file saved to:\n{output_path}\n\n{report['redactions']} item(s) redacted."
        if report["warnings"]:
            msg += "\n\nPlease check:\n- " + "\n- ".join(report["warnings"])
            messagebox.showwarning("⚠️ Saved with warnings", msg)
        else:
            messagebox.showinfo("✅ Success", msg)

    def show_loader(self, message):
        self.loader_win = tb.Toplevel(self.root)
        self.loader_win.title("Processing...")
        self.loader_win.geometry("300x100")
        self.loader_win.resizable(False, False)
        self.loader_win.grab_set()

        tb.Label(self.loader_win, text=message, font=("Times New Roman", 12)).pack(pady=10)
        self.spinner = tb.Floodgauge(self.loader_win, mode='indeterminate', bootstyle='info')
        self.spinner.pack(pady=10, fill='x', padx=20)
        self.spinner.start()

    def hide_loader(self):
        if hasattr(self, 'spinner') and self.spinner:
            self.spinner.stop()
        if hasattr(self, 'loader_win') and self.loader_win:
            self.loader_win.grab_release()
            self.loader_win.destroy()
            self.loader_win = None

if __name__ == "__main__":
    root = tb.Window(themename="journal")
    app = PiiRedactorApp(root)
    root.mainloop()