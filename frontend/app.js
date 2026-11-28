// 1. Function to Index PDF
async function uploadPdfFile() {
  const fileInput = document.getElementById("pdfFileInput");
  const responseBox = document.getElementById("aiResponse");

  if (!fileInput.files || fileInput.files.length === 0) {
    responseBox.innerText = "⚠️ Please select a PDF file first!";
    return;
  }

  const file = fileInput.files[0];
  const formData = new FormData();
  formData.append("file", file);

  // Initial loading state
  responseBox.innerText = `⏳ Uploading and indexing '${file.name}' into VeraDB...`;

  try {
    const res = await fetch("http://127.0.0.1:8000/upload_pdf_file", {
      method: "POST",
      body: formData
    });

    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.detail || `Server returned status ${res.status}`);
    }

    const data = await res.json();
    
    // Explicit DONE message once response returns!
    responseBox.innerText = `✅ DONE! ${data.message} (${data.chunks} chunks stored into memory)`;

    // Refresh database statistics and top active nodes badge automatically
    if (typeof loadStats === "function") {
      loadStats();
    }

  } catch (err) {
    console.error("Upload Error:", err);
    responseBox.innerText = `❌ Upload Failed: ${err.message}`;
  }
}

// 2. Function to Ask Gemini
async function askQuestion() {
  const question = document.getElementById("userQuestion").value;
  const responseBox = document.getElementById("aiResponse");

  if (!question) {
    responseBox.innerText = "Please type a question first!";
    return;
  }

  responseBox.innerText = "Gemini is thinking...";

  try {
    const res = await fetch("http://127.0.0.1:8000/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: question })
    });
    const data = await res.json();
    responseBox.innerText = `💬 Answer: ${data.answer || data.message}`;
  } catch (err) {
    responseBox.innerText = "Error fetching answer from VeraDB backend.";
  }
}