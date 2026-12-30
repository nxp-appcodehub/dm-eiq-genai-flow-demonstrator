# Moorcheh Edge PC assistant

A standalone PC prototype inspired by the NXP eIQ chat interface. It uses Moorcheh Edge for vector retrieval and Ollama for local embeddings and answer generation. It does not run or modify NXP’s proprietary ARM64 runtime, GUI wheel or Neutron acceleration.

## Start on Windows

Requirements are Python 3, Docker Desktop, the Moorcheh Edge image `moorcheh/moorcheh-edge:0.2.4`, an installed Edge license at `~/.moorcheh-edge/license.key`, and Ollama with the `nomic-embed-text` and `qwen2.5:1.5b` models.

From this folder run

```powershell
ollama pull nomic-embed-text
ollama pull qwen2.5:1.5b
.\start.ps1
```

If Ollama is not yet running, start `ollama serve` in another terminal before pulling models. Open http://127.0.0.1:8765. The startup script launches the dedicated Edge container and starts Ollama if needed. Install PDF support with `python -m pip install pypdf` for text PDFs. TXT and Markdown work without extra packages.

The app indexes three synthetic pump documents on first run. Add local files from the sidebar, then ask questions. It displays sources, embedding plus retrieval time, time to first token, and total answer time. Timings include local model work where indicated.

Documents are saved in `data/documents.json`. Edge uses a temporary data mount and the app rebuilds its dedicated store on startup. The dedicated store is `nxp_pc_demo`. Do not point it at an existing production store.

Stop the app with Ctrl+C. To stop the dedicated Edge container run `docker stop nxp-moorcheh-pc-demo`. The script leaves Ollama running if it started it.

If the demo was started in the background, run `.\stop.ps1` to stop its recorded app process and dedicated container. Ollama is left running for other applications.

## Local voice

Install `faster-whisper` in the demo's `.venv` and cache the `Systran/faster-whisper-base.en` model in the Hugging Face cache. The microphone records until stopped, then fills the question box for review. Read aloud uses an English voice marked local by the browser when available.

The light chat layout follows the documented NXP interaction patterns. It is an original browser implementation and does not reproduce the proprietary NXP GUI pixel for pixel.

## Configuration

Environment variables `CHAT_MODEL`, `EMBED_MODEL`, `EDGE_URL`, `EDGE_STORE`, `OLLAMA_URL` and `PORT` override the defaults. Use a fresh store and rebuild the index when changing the embedding model. The app binds to localhost.
