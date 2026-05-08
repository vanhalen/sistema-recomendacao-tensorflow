import 'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js';
import { workerEvents } from '../events/constants.js';
console.log('Model training worker initialized');
let _globalCtx = {};
let _model = null;

// Peso para cada feature (categoria, cor, preço, idade)
const WEIGHTS = {
    category: 0.4,
    color: 0.3,
    price: 0.2,
    age: 0.1,
}

//Formula: (value - min) / (max - min)
const normalize = (value, min, max) => {
    return (value - min) / (max - min) || 1;
}

/**
 * pré-processamento dos dados, criação de indices, computação de médias, etc.
 */
function makeContext(products, users) {
    const ages = users.map(u => u.age);
    const prices = products.map(p => p.price);
    const minAge = Math.min(...ages);
    const maxAge = Math.max(...ages);
    const minPrice = Math.min(...prices);
    const maxPrice = Math.max(...prices);

    const colors = [...new Set(products.map(p => p.color))];
    const categories = [...new Set(products.map(p => p.category))];

    const colorIndex = Object.fromEntries(
        colors.map((color, index) => {return [color, index]})
    )
    const categoriesIndex = Object.fromEntries(
        categories.map((category, index) => {return [category, index]})
    )
    // computar a média de idade dos compradores por produto
    // (ajuda a personalizar)
    const midAge = (minAge + maxAge) / 2;
    const ageSums = {};
    const ageCounts = {};

    users.forEach(u => {
        u.purchases.forEach(p => {
            ageSums[p.name] = (ageSums[p.name] || 0) + u.age;
            ageCounts[p.name] = (ageCounts[p.name] || 0) + 1;
        });
    });


    const productAvgAgeNorm = Object.fromEntries(
        products.map(product => {
            const avg = ageCounts[product.name] ? ageSums[product.name] / ageCounts[product.name] : midAge;
            return [product.name, normalize(avg, minAge, maxAge)];
        })
    )

    return {
        products,
        users,
        colorIndex,
        categoriesIndex,
        minAge,
        maxAge,
        minPrice,
        maxPrice,
        numCategories: categories.length,
        numColors: colors.length,
        // price + age + category + color
        dimensions: 2 + categories.length + colors.length,
        productAvgAgeNorm,
    }
}

/**
 * Transforma em um vetor one-hot já aplicando o peso da feature
 * tf.oneHot exemplo:
 * "vermelho" → índice 0 → [1, 0, 0]
 * "azul" → índice 1 → [0, 1, 0]
 * "verde" → índice 2 → [0, 0 ,1]
 * tf.oneHot(índice, comprimento) = [0, 0, 1]
 * tf.mul(peso) = [0, 0, 0.3] // Aplica o peso na recomendação para destacar o mais relevante
 */
const oneHotWeighted = (index, length, weight) => {
    return tf.oneHot(index, length).cast('float32').mul(weight);
}

/**
 * Transforma um produto em um vetor numérico
 * price, age, category, color -> [0.5, 0.3, 0.2, 0.1]
 */
function encodeProduct(product, context) {
    // Normaliza os dados para ficar de 0 a 1 e aplica o peso na recomendação
    const price = tf.tensor1d([
        normalize(
            product.price,
            context.minPrice,
            context.maxPrice
        ) * WEIGHTS.price
    ]);

    const age = tf.tensor1d([
        (
            context.productAvgAgeNorm[product.name] ?? 0.5
        ) * WEIGHTS.age
    ]);

    const category = oneHotWeighted(
        context.categoriesIndex[product.category],
        context.numCategories,
        WEIGHTS.category
    );

    const color = oneHotWeighted(
        context.colorIndex[product.color],
        context.numColors,
        WEIGHTS.color
    );

    return tf.concat1d([price, age, category, color]);

}

/**
 * Descreve o gosto do usuário em um vetor numérico, baseado na média de produtos comprados
 * price, age, category, color -> [0.5, 0.3, 0.2, 0.1]
 */
function encodeUser(user, context) {
    if (user.purchases.length) {
        return tf.stack(
            user.purchases.map(
                product => encodeProduct(product, context)
            )
        ).mean(0)
        .reshape([1, context.dimensions])
    }
    return tf.concat1d(
        [
            tf.zeros([1]), // preço será ignorado
            tf.tensor1d([
                normalize(user.age, context.minAge, context.maxAge) * WEIGHTS.age
            ]),
            tf.zeros([context.numCategories]), // categoria será ignorada
            tf.zeros([context.numColors]), // cor será ignorada
        ]
    ).reshape([1, context.dimensions]);
}

/**
 * Cria os dados de treinamento para o modelo.
 * Gera todas as combinações usuário × produto, marca quais o usuário comprou (1) e quais não comprou (0),
 * e devolve isso no formato que o TensorFlow precisa para treinar.
 */
function createTrainingData(context) {
    const inputs = [];
    const labels = [];

    // para cada usuário com compras, criar os dados de treinamento
    // filtra apenas os usuários que têm compras
    context.users.filter(user => user.purchases.length).forEach(user => {
        const userVector = encodeUser(user, context).dataSync();
        context.products.forEach(product => {
            const productVector = encodeProduct(product, context).dataSync();

            const label = user.purchases.some(
                purchase => purchase.name === product.name
            ) ? 1 : 0;

            // combinar o user + product
            inputs.push([...userVector, ...productVector]);
            labels.push(label);
        });
    })

    return {
        xs: tf.tensor2d(inputs),
        ys: tf.tensor2d(labels, [labels.length, 1]),
        inputDimension: context.dimensions * 2 , // tamanho userVector + productVector
    }
}

/**
 * Configura e treina o modelo neural.
 * Define a arquitetura da rede (4 camadas, afunilando até uma saída binária),
 * configura como ela aprende (Adam + binary cross-entropy) e treina por
 * 100 épocas, reportando o progresso a cada época.
 * Retorna o modelo treinado.
 */
async function configureNeuralNetworkAndTrain(trainingData) { 
    const model = tf.sequential(); // monta a rede

    model.add(tf.layers.dense({ inputShape: [trainingData.inputDimension], units: 128, activation: 'relu' }));
    model.add(tf.layers.dense({ units: 64, activation: 'relu' })); // continua aprendendo
    model.add(tf.layers.dense({ units: 32, activation: 'relu' })); // continua aprendendo

    model.add(tf.layers.dense({ units: 1, activation: 'sigmoid' })); // saída binária

    model.compile({ optimizer: tf.train.adam(0.01), loss: 'binaryCrossentropy', metrics: ['accuracy'] });

    // treina o modelo
    await model.fit(trainingData.xs, trainingData.ys, {
        epochs: 100,
        shuffle: true,
        batchSize: 32,
        callbacks:
            {
                onEpochEnd: (epoch, logs) => {
                    postMessage({
                        type: workerEvents.trainingLog,
                        epoch,
                        loss: logs.loss,
                        accuracy: logs.acc,
                    });
                }
            }
    })

    return model;
}

/**
 * Treina o modelo neural.
 * Carrega os produtos, cria o contexto, cria os dados de treinamento,
 * configura e treina o modelo, e atualiza o progresso do treinamento.
 * Retorna o modelo treinado.
 */
async function trainModel({ users }) {
    console.log('Training model with users:', users)

    postMessage({ type: workerEvents.progressUpdate, progress: { progress: 50 } });
    const products = await (await fetch('../../data/products.json')).json();


    const context = makeContext(products, users);
    context.productVectors = products.map(product => {
        return {
            name: product.name,
            meta: { ...product },
            vector: encodeProduct(product, context),
        };
    });

    _globalCtx = context;

    const trainingData = createTrainingData(context);

    _model = await configureNeuralNetworkAndTrain(trainingData);

    postMessage({ type: workerEvents.progressUpdate, progress: { progress: 100 } });
    postMessage({ type: workerEvents.trainingComplete });
}

/**
 * Gera recomendações para um usuário.
 * Converte o user em um tensor, cria os pares de entrada para cada produto,
 * faz a predição do score de cada produto, e retorna as recomendações ordenadas.
 */
function recommend(user, ctx) {
    // barra o treinamento se não tiver modelo
    if (!_model) return;
    const context = _globalCtx;

    /*
    *Converte o user em um tensor
    * preço,categoria e cor igorado, idade será normalizada
    * transforma as infs do user no mesmo formato numérico p/ treinar o modelo
    */
    const userVector = encodeUser(user, context).dataSync();

    /*
    * Isso é apenas para o teste, o ideial é armazenar esses vetores em um DB
    * Faz uma consulta (exemplo: encontre os 200 produtos mais similares ao user)
    * E executar o _model.predict() pra validar o score de cada produto
    *
    * inputs será mandado para prediçao
    * Vai criar os pares de entrada para cada produto concatenando o userVector e o productVector
    */
    const inputs = context.productVectors.map(({ vector }) => {
        return [...userVector, ...vector.dataSync()];
    });

    const inputTensor = tf.tensor2d(inputs); // converte em um unico tensor
    const predictions = _model.predict(inputTensor); // faz a prediçao (roda a rede neural)

    const scores = predictions.dataSync(); // extrai os scores em array js normal
    const recommendations = context.productVectors.map((item, index) => {
        return {
            ...item.meta,
            name: item.name,
            score: scores[index], // previsão do modelo para este produto
        }
    })

    const sortedItems = recommendations.sort((a, b) => b.score - a.score);

    postMessage({
        type: workerEvents.recommend,
        user,
        recommendations: sortedItems,
    });
}


const handlers = {
    [workerEvents.trainModel]: trainModel,
    [workerEvents.recommend]: d => recommend(d.user, _globalCtx),
};

self.onmessage = e => {
    const { action, ...data } = e.data;
    if (handlers[action]) handlers[action](data);
};
