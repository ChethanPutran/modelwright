# Frontend image: build the Vite app, serve it with nginx. nginx also proxies /api/ and /ws/ to the `backend` service
# (nginx.conf), so the app uses relative URLs and .env is not needed (it is excluded by .dockerignore).

# Stage 1: build (Vite 8 needs Node 20.19+)
FROM node:26-alpine AS builder
WORKDIR /app
COPY package.json package-lock.json ./
# Dev dependencies are needed: Vite and its plugins are build tools.
RUN npm ci
COPY . .
RUN npm run build

# Stage 2: serve
FROM nginx:alpine
COPY --from=builder /app/dist /usr/share/nginx/html
COPY nginx.conf /etc/nginx/conf.d/default.conf
EXPOSE 80
CMD ["nginx", "-g", "daemon off;"]
