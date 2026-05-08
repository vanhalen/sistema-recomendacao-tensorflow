import { View } from './View.js';

const PRODUCT_ICONS = {
    1: 'bi bi-headphones',
    2: 'bi bi-smartwatch',
    3: 'bi bi-speaker',
    4: 'ph ph-t-shirt',
    5: 'ph ph-pants',
    6: 'ph ph-sneaker',
    8: 'ph ph-baseball-cap',
    9: 'bi bi-backpack',
    10: 'bi bi-sunglasses',
};
const DEFAULT_PRODUCT_ICON = 'bi bi-bag-heart';

const COLOR_MAP = {
    'preto':    '#1f2937',
    'prata':    '#9ca3af',
    'azul':     '#2563eb',
    'branco':   '#cbd5e1',
    'vermelho': '#dc2626',
    'bege':     '#d4a373',
    'cinza':    '#6b7280',
    'marrom':   '#78350f',
};
const DEFAULT_COLOR = '#6366f1';

export class ProductView extends View {
    // DOM elements
    #productList = document.querySelector('#productList');

    #buttons;
    // Templates and callbacks
    #productTemplate;
    #onBuyProduct;

    constructor() {
        super();
        this.init();
    }

    async init() {
        this.#productTemplate = await this.loadTemplate('./src/view/templates/product-card.html');
    }

    onUserSelected(user) {
        // Enable buttons if a user is selected, otherwise disable them
        this.setButtonsState(user.id ? false : true);
    }

    registerBuyProductCallback(callback) {
        this.#onBuyProduct = callback;
    }

    render(products, disableButtons = true) {
        if (!this.#productTemplate) return;
        const html = products.map(product => {
            const colorKey = (product.color || '').toLowerCase().trim();
            return this.replaceTemplate(this.#productTemplate, {
                id: product.id,
                name: product.name,
                category: product.category,
                price: product.price,
                color: product.color,
                icon: PRODUCT_ICONS[product.id] || DEFAULT_PRODUCT_ICON,
                iconColor: COLOR_MAP[colorKey] || DEFAULT_COLOR,
                product: JSON.stringify(product)
            });
        }).join('');

        this.#productList.innerHTML = html;
        this.attachBuyButtonListeners();

        // Disable all buttons by default
        this.setButtonsState(disableButtons);
    }

    setButtonsState(disabled) {
        if (!this.#buttons) {
            this.#buttons = document.querySelectorAll('.buy-now-btn');
        }
        this.#buttons.forEach(button => {
            button.disabled = disabled;
        });
    }

    attachBuyButtonListeners() {
        this.#buttons = document.querySelectorAll('.buy-now-btn');
        this.#buttons.forEach(button => {

            button.addEventListener('click', (event) => {
                const product = JSON.parse(button.dataset.product);
                const originalText = button.innerHTML;

                button.innerHTML = '<i class="bi bi-check-circle-fill"></i><span>Adicionado</span>';
                button.classList.remove('bg-brand-600', 'hover:bg-brand-700');
                button.classList.add('bg-emerald-600', 'hover:bg-emerald-700');
                setTimeout(() => {
                    button.innerHTML = originalText;
                    button.classList.remove('bg-emerald-600', 'hover:bg-emerald-700');
                    button.classList.add('bg-brand-600', 'hover:bg-brand-700');
                }, 500);
                this.#onBuyProduct(product, button);

            });
        });
    }
}
