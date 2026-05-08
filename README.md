# Recomendação de Produtos com TensorFlow

Uma aplicação web que exibe perfis de usuários e uma lista de produtos, permitindo registrar compras para gerar recomendações inteligentes no futuro utilizando TensorFlow.js.

## 🌐 Acesse a demonstração

[https://sistemarecomendacao.rodrigorchagas.com.br](https://sistemarecomendacao.rodrigorchagas.com.br)

## ⭐ Arquivo principal

O coração do projeto é o worker de treinamento e recomendação:

- [`src/workers/modelTrainingWorker.js`](src/workers/modelTrainingWorker.js)

É nele que acontecem a codificação dos dados (produtos e usuários em vetores numéricos), a montagem da rede neural com TensorFlow.js, o treinamento do modelo e a geração das recomendações. Recomenda-se começar a leitura por esse arquivo.

## 📁 Estrutura do Projeto

```text
.
├── index.html
├── index.js
├── view/
├── controller/
├── service/
└── data/
```

### Descrição dos diretórios

- `index.html` — Arquivo principal da aplicação
- `index.js` — Ponto de entrada da aplicação
- `view/` — Classes responsáveis pela interface e templates
- `controller/` — Controladores que conectam as views aos serviços
- `service/` — Regras de negócio e manipulação de dados
- `data/` — Arquivos JSON com dados de usuários e produtos

---

## 🚀 Como executar o projeto

### 1. Instale as dependências

```bash
npm install
```

### 2. Inicie a aplicação

```bash
npm start
```

### 3. Acesse no navegador

```text
http://localhost:8080
```

---

## ✨ Funcionalidades

- Seleção de perfil de usuário com exibição de detalhes
- Exibição do histórico de compras anteriores
- Listagem de produtos com funcionalidade "Comprar Agora"
- Rastreamento de compras usando `sessionStorage`

---

## 🔮 Melhorias futuras

- Motor de recomendação baseado em TensorFlow.js
- Análise de similaridade entre usuários
- Recomendação de produtos com base no histórico de compras

---

## 🛠 Tecnologias utilizadas

- JavaScript
- HTML5
- CSS3
- TensorFlow.js

---

## 📄 Licença

Distribuído sob a licença MIT. Consulte o arquivo [LICENSE](LICENSE) para mais informações.