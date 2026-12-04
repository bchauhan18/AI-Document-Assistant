import os

from flask import Flask, request, render_template
from werkzeug.utils import secure_filename

from services.rag_service import process_pdfs, search_chunks


app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# In-memory session state (single-user dev server).
# Re-uploading a PDF replaces this; asking further questions re-uses it.
chunks = None
embeddings = None
index = None


@app.route("/", methods=["GET", "POST"])
def home():

    global chunks, embeddings, index

    answer = ""
    message = ""

    if request.method == "POST":

        # Only keep files that were actually selected (an empty file
        # input still shows up in getlist() with filename == "").
        pdf_files = [
            f for f in request.files.getlist("pdf")
            if f and f.filename
        ]

        question = request.form.get("question", "").strip()

        # Process PDF(s) when new file(s) are uploaded
        if pdf_files:

            invalid = [
                f.filename for f in pdf_files
                if not f.filename.lower().endswith(".pdf")
            ]

            if invalid:
                message = (
                    "Please upload PDF files only. Invalid file(s): "
                    + ", ".join(invalid)
                )

                return render_template(
                    "index.html",
                    answer=answer,
                    message=message
                )

            try:

                pdf_paths = []

                for f in pdf_files:
                    filename = secure_filename(f.filename)
                    pdf_path = os.path.join(UPLOAD_FOLDER, filename)
                    f.save(pdf_path)
                    pdf_paths.append(pdf_path)

                chunks, embeddings, index = process_pdfs(pdf_paths)

                names = ", ".join(os.path.basename(p) for p in pdf_paths)
                message = (
                    f"{len(pdf_paths)} PDF(s) uploaded and processed "
                    f"successfully ({names}). You can now ask questions."
                )

            except Exception as e:

                chunks, embeddings, index = None, None, None
                message = f"Could not process the PDF(s): {e}"

                return render_template(
                    "index.html",
                    answer=answer,
                    message=message
                )

        # Answer the question against whatever has been processed so far
        if question:

            if index is None:

                message = "Please upload a PDF before asking a question."

            else:

                try:
                    answer = search_chunks(
                        question,
                        chunks,
                        index
                    )
                except Exception as e:
                    answer = f"Error while answering the question: {e}"

        else:

            if not message:
                message = "Please enter a question."

    return render_template(
        "index.html",
        answer=answer,
        message=message
    )


if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)