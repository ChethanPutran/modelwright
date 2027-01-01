# Frontend image: build the Vite app and the documentation site, serve both with nginx (the documentation at /docs/).
# The build needs the repository root as the extra context `repo`, for docs/ and mkdocs.yml; Compose passes it. By hand:
#   docker build --build-context repo=. frontend
# nginx also proxies /api/ and /ws/ to the `backend` service
# (nginx.conf), so the app uses relative URLs and .env is not needed (it is excluded by .dockerignore).

# Stage 1: build (Vite 8 needs Node 20.19+)
FROM node:26-alpine AS builder
WORKDIR /app
COPY package.json package-lock.json ./
# Dev dependencies are needed: Vite and its plugins are build tools.
RUN npm ci
COPY . .
RUN npm run build

# Stage 2: the documentation site; a broken link fails the build
FROM python:3.12-alpine AS docs
WORKDIR /site
COPY --from=repo docs/requirements.txt ./docs/requirements.txt
RUN pip install --no-cache-dir -r docs/requirements.txt
COPY --from=repo mkdocs.yml ./
COPY --from=repo docs ./docs
RUN mkdocs build --strict --site-dir /out

# Stage 3: serve
FROM nginx:alpine
COPY --from=builder /app/dist /usr/share/nginx/html
COPY --from=docs /out /usr/share/nginx/html/docs
COPY nginx.conf /etc/nginx/conf.d/default.conf
EXPOSE 80
CMD ["nginx", "-g", "daemon off;"]
