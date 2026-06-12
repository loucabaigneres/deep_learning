const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d', { willReadFrequently: true });
let isDrawing = false;

// --- 1. LOGIQUE DE DESSIN BASIQUE ---
ctx.strokeStyle = 'white'; // On dessine en blanc sur fond noir (comme MNIST)
ctx.lineWidth = 15;
ctx.lineCap = 'round';

canvas.addEventListener('mousedown', () => isDrawing = true);
canvas.addEventListener('mouseup', () => { isDrawing = false; ctx.beginPath(); });
canvas.addEventListener('mousemove', draw);

function draw(event) {
  if (!isDrawing) return;
  const rect = canvas.getBoundingClientRect();
  ctx.lineTo(event.clientX - rect.left, event.clientY - rect.top);
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(event.clientX - rect.left, event.clientY - rect.top);
}

function clearCanvas() {
  ctx.fillStyle = 'black';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  document.getElementById('result').innerText = "?";
}

// Initialisation du fond en noir
clearCanvas();

// --- 2. LOGIQUE DE PRÉDICTION ONNX ---
  // async function predict() {
  //   document.getElementById('result').innerText = "Calcul en cours...";

  //   try {
  //     // A. Chargement du modèle ONNX (à ne faire qu'une fois dans une vraie app)
  //     const session = await ort.InferenceSession.create('./mnist_mlp_standalone.onnx');

  //     // B. Prétraitement : réduire l'image 280x280 en 28x28
  //     // On crée un canvas temporaire pour faire la réduction
  //     const tempCanvas = document.createElement('canvas');
  //     tempCanvas.width = 28;
  //     tempCanvas.height = 28;
  //     const tempCtx = tempCanvas.getContext('2d');
  //     tempCtx.drawImage(canvas, 0, 0, 28, 28);
      
  //     // On récupère les pixels bruts (RGBA) de la petite image
  //     const imgData = tempCtx.getImageData(0, 0, 28, 28).data;

  //     // C. Création du Tenseur Float32 (1 image, 1 canal, 28 hauteur, 28 largeur)
  //     const float32Data = new Float32Array(1 * 1 * 28 * 28);
      
  //     // On convertit les pixels RGBA en un seul canal (niveaux de gris)
  //     for (let i = 0; i < 28 * 28; i++) {
  //       // imgData contient [R, G, B, A, R, G, B, A...]. 
  //       // Puisqu'on a dessiné en blanc, on peut juste prendre le canal Rouge (indice i * 4)
  //       // On normalise la valeur entre 0.0 et 1.0 (comme dans le dataset MNIST original)
  //       float32Data[i] = imgData[i * 4] / 255.0;
  //     }

  //     // On formate ce tableau pour ONNX Runtime Web
  //     const tensor = new ort.Tensor('float32', float32Data, [1, 1, 28, 28]);

  //     // D. Lancement de l'inférence
  //     // 'input_image' est le nom que nous avons défini dans `input_names` lors de l'export Python
  //     const feeds = { input_image: tensor }; 
  //     const results = await session.run(feeds);

  //     // E. Lecture du résultat
  //     // 'predictions' est le nom défini dans `output_names`
  //     const output = results.predictions.data; 
      
  //     // On cherche l'index qui a le plus grand score (l'équivalent de argmax)
  //     let maxScore = -Infinity;
  //     let predictedClass = -1;
  //     for (let i = 0; i < output.length; i++) {
  //       if (output[i] > maxScore) {
  //         maxScore = output[i];
  //         predictedClass = i;
  //       }
  //     }

  //     // F. Affichage !
  //     document.getElementById('result').innerText = predictedClass;

  //   } catch (e) {
  //     console.error("Erreur d'inférence :", e);
  //     document.getElementById('result').innerText = "Erreur (voir console)";
  //   }
  // }

// --- 2. LOGIQUE D'APPEL À L'API (BACKEND) ---
async function predict() {
  document.getElementById('result').innerText = "Envoi au serveur...";

  // On transforme le dessin du canvas en fichier PNG (Blob)
  canvas.toBlob(async (blob) => {
    // On prépare le "colis" (FormData) qui contiendra notre fichier
    const formData = new FormData();
    formData.append('file', blob, 'dessin.png');

    try {
      // On envoie le colis à notre API FastAPI dans Docker
      const response = await fetch('http://127.0.0.1:8000/predict', {
        method: 'POST',
        body: formData
      });

      // On attend et on lit la réponse JSON
      const data = await response.json();

      // Affichage du résultat
      if (data.status === 'success') {
        document.getElementById('result').innerText = data.prediction;
      } else {
        document.getElementById('result').innerText = "Erreur côté API";
      }

    } catch (e) {
      console.error("Erreur de communication :", e);
      document.getElementById('result').innerText = "Serveur injoignable";
    }
  }, 'image/png'); // Format du fichier envoyé
}
