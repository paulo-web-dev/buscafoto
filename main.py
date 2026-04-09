import pathlib
import face_recognition
import numpy as np
import faiss
import pickle
import os
from fastapi import FastAPI, File, UploadFile, HTTPException

app = FastAPI()

# Onde o Docker vai enxergar as fotos do seu servidor
PASTA_FOTOS = pathlib.Path("/app/fotos_galeria")
INDEX_FILE = "dados/faces.index"
IDS_FILE = "dados/faces_ids.pkl"

os.makedirs("dados", exist_ok=True)
if os.path.exists(INDEX_FILE):
    index = faiss.read_index(INDEX_FILE)
    with open(IDS_FILE, "rb") as f:
        known_ids = pickle.load(f)
else:
    index = faiss.IndexFlatL2(128)
    known_ids = []

def salvar_banco():
    faiss.write_index(index, INDEX_FILE)
    with open(IDS_FILE, "wb") as f:
        pickle.dump(known_ids, f)

@app.post("/api/indexar-local")
async def indexar_local():
    """Varre a pasta de 6 mil fotos e aprende os rostos."""
    formatos = [".jpg", ".jpeg", ".png"]
    fotos_processadas = 0
    
    if not PASTA_FOTOS.exists():
        return {"erro": "Pasta de fotos não encontrada."}

    # rglog("*") faz ele procurar as fotos soltas ou dentro de subpastas
    for arquivo in PASTA_FOTOS.rglob("*"):
        if arquivo.suffix.lower() in formatos:
            try:
                # O ID será o nome do arquivo (ex: IMG_1819.jpeg)
                foto_id = arquivo.name 
                img = face_recognition.load_image_file(str(arquivo))
                encodings = face_recognition.face_encodings(img)
                
                for encoding in encodings:
                    vector = np.array([encoding], dtype=np.float32)
                    index.add(vector)
                    known_ids.append(foto_id)
                fotos_processadas += 1
            except Exception as e:
                print(f"Pulei {arquivo.name}")

    salvar_banco()
    return {"status": "Sucesso", "total_lido": fotos_processadas}

@app.post("/api/buscar")
async def buscar_selfie(file: UploadFile = File(...)):
    """Recebe a selfie e devolve o nome dos arquivos onde achou a pessoa."""
    image_data = await file.read()
    with open("temp_selfie.jpg", "wb") as f:
        f.write(image_data)
        
    img = face_recognition.load_image_file("temp_selfie.jpg")
    encodings = face_recognition.face_encodings(img)
    os.remove("temp_selfie.jpg")
    
    if not encodings:
        raise HTTPException(status_code=400, detail="Rosto não encontrado na selfie.")
        
    selfie_vector = np.array([encodings[0]], dtype=np.float32)
    k = 50 
    distances, indices = index.search(selfie_vector, k)
    
    fotos_encontradas = []
    for dist, idx in zip(distances[0], indices[0]):
        if idx != -1 and dist < 0.45:
            fotos_encontradas.append(known_ids[idx])
            
    fotos_unicas = list(set(fotos_encontradas))
    return {"status": "sucesso", "arquivos": fotos_unicas}