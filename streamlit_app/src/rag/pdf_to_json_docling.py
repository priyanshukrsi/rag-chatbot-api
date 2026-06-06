from docling.document_converter import DocumentConverter
from pathlib import Path
import json

def extract_text_from_pdf(pdf_path, export_format="json"):
    converter = DocumentConverter()
    result = converter.convert(Path(pdf_path))   
    doc = result.document                        

    if export_format == "json":
        return doc.export_to_dict()

    elif export_format == "text":
        doc_dict = doc.export_to_dict()
        texts = []

        def collect_text(d):
            if isinstance(d, dict):
                if "text" in d and d["text"].strip():
                    texts.append(d["text"])
                for v in d.values():
                    collect_text(v)
            elif isinstance(d, list):
                for item in d:
                    collect_text(item)

        collect_text(doc_dict)
        return "\n".join(texts)

    else:
        raise ValueError(f"Unsupported export format: {export_format}")


if __name__ == "__main__":
    input_dir = Path(r"C:\Users\Priyanshu9.Singh\Desktop\courses\RAG\RAG_Bot\priyanshu_personal_chatbot\streamlit_app\data\raw_docs")
    output_dir = Path(r"C:\Users\Priyanshu9.Singh\Desktop\courses\RAG\RAG_Bot\priyanshu_personal_chatbot\streamlit_app\data\json_data_extracted")
    output_dir.mkdir(parents=True, exist_ok=True)

    for pdf_file in input_dir.glob("*.pdf"):
        print(f"Processing {pdf_file.name} ...")
        try:
            data = extract_text_from_pdf(pdf_file, export_format="json")

            output_file = output_dir / f"{pdf_file.stem}.json"
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)

            print(f"Saved: {output_file}")
        except Exception as e:
            print(f"Failed on {pdf_file.name}: {e}")