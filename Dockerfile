FROM node:24-bookworm-slim@sha256:57701ab7c5e907b8a28c043c4ae5dad66156fc2016bc05602f07d688cf2c0202
WORKDIR /app
COPY server.mjs package.json ./
COPY demo/index.html demo/lesson.html demo/icon.svg demo/style.css demo/lab.css \
     demo/app.js demo/core.js demo/lab.js demo/camera.js demo/worker.js demo/portrait.js demo/inference.js \
     demo/history.json demo/curve.json demo/weights.bin \
     demo/tiny.js demo/tiny.bin demo/tiny.wasm demo/studio.js demo/studio.bin demo/engine.wasm demo/credits.txt demo/puffin.svg ./demo/
ENV CONTAINER_MODE=1 NODE_ENV=production
EXPOSE 8080
USER node
CMD ["node", "--permission", "--allow-fs-read=/app", "server.mjs"]
