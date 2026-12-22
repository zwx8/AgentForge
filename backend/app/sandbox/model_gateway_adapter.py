"""Trusted container-side relay, executed with python -I via docker exec."""
import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer

LIMIT = 256 * 1024

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def setup(self):
        super().setup()
        self.connection.settimeout(10)

    def do_GET(self):
        self.forward()

    def do_POST(self):
        self.forward()

    def forward(self):
        if (self.command, self.path) not in {
            ('GET', '/api/tags'),
            ('POST', '/api/chat'),
            ('POST', '/api/embeddings'),
            ('POST', '/api/embed'),
            ('GET', '/v1/models'),
            ('POST', '/v1/chat/completions'),
            ('POST', '/v1/embeddings'),
        }:
            self.send_error(403)
            return
        try:
            if self.headers.get('Transfer-Encoding'):
                raise ValueError()
            n = int(self.headers.get('Content-Length', '0'))
            if not 0 <= n <= LIMIT:
                raise ValueError()
            body = self.rfile.read(n)
            if len(body) != n:
                raise ValueError()
            request = {'method': self.command, 'path': self.path, 'body': body.decode('utf-8')}
            print(json.dumps(request, ensure_ascii=True), flush=True)
            line = sys.stdin.buffer.readline(4 * 1024 * 1024)
            response = json.loads(line)
            data = json.dumps(response['body'], ensure_ascii=False).encode('utf-8')
            self.send_response(response['status'])
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except (ValueError, OSError, KeyError):
            self.close_connection = True

if __name__ == '__main__':
    server = HTTPServer(('127.0.0.1', 11434), Handler)
    print('READY', flush=True)
    server.serve_forever()
