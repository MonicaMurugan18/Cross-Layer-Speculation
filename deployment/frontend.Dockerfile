# React/Vite frontend: build the static bundle, then serve it with nginx.
#
# BUILD CONTEXT MUST BE THE REPOSITORY ROOT:
#   docker build -f deployment/frontend.Dockerfile -t clspec-frontend .
#
# IMPORTANT - VITE_API_BASE_URL is a BUILD-TIME value. Vite inlines it into the
# bundle, so it must be supplied as a build arg, not a runtime env var:
#
#   Same-origin (recommended, uses the nginx /api proxy below):
#     docker build -f deployment/frontend.Dockerfile -t clspec-frontend .
#     (leave VITE_API_BASE_URL empty - the app then issues relative requests)
#
#   Separate backend host:
#     docker build -f deployment/frontend.Dockerfile \
#       --build-arg VITE_API_BASE_URL=<BACKEND_URL> -t clspec-frontend .

# ---------- stage 1: build ----------
FROM node:24-slim AS build

WORKDIR /app/frontend

# Install dependencies from the lockfile first (cached independently of source).
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci

COPY frontend/ ./

# Empty default = same-origin relative API requests (see frontend/src/services/api.js).
ARG VITE_API_BASE_URL=""
ENV VITE_API_BASE_URL=${VITE_API_BASE_URL}

RUN npm run build

# ---------- stage 2: serve ----------
FROM nginx:alpine

# SPA routing + optional /api reverse proxy to the backend service.
COPY deployment/nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /app/frontend/dist /usr/share/nginx/html

EXPOSE 80

# nginx:alpine's default CMD already starts nginx in the foreground.
