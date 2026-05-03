# Instalar e carregar pacotes necessários, se ainda não estiverem instalados
if (!require(caret)) install.packages("caret")
if (!require(class)) install.packages("class")
if (!require(e1071)) install.packages("e1071")
if (!require(randomForest)) install.packages("randomForest")
if (!require(nnet)) install.packages("nnet")

library(caret)
library(class)
library(e1071)
library(randomForest)
library(nnet)

# Carregar o novo dataset de Diabetes
dados <- read.csv("10 - Diabetes - Dados.csv")

# Separar atributos e rótulos
# Coluna 1 ('num') é um ID e será ignorada.
# Colunas 2 a 9 são os atributos.
# Coluna 10 ('diabetes') é o rótulo.
atributos <- dados[, 2:9]
rotulos <- dados[, 10]

# Normalização dos dados (importante para KNN e SVM)
normalizar <- function(x) {
  # Adicionado um pequeno valor (epsilon) para evitar divisão por zero se max(x) == min(x)
  epsilon <- 1e-10
  return ((x - min(x)) / (max(x) - min(x) + epsilon))
}
atributos_norm <- as.data.frame(lapply(atributos, normalizar))

# Juntar dados normalizados com os rótulos
# A coluna de rótulos agora se chama 'diabetes'
dados_norm <- cbind(atributos_norm, diabetes = as.factor(rotulos))

# Criar índices para hold-out (70% treino, 30% teste)
set.seed(2045)
indices_treino <- createDataPartition(dados_norm$diabetes, p = 0.7, list = FALSE)
dados_treino <- dados_norm[indices_treino, ]
dados_teste <- dados_norm[-indices_treino, ]

# Separar atributos e rótulos para treino e teste
# Agora são 8 atributos (colunas 1 a 8)
treino_atributos <- dados_treino[, 1:8]
treino_rotulos <- dados_treino$diabetes
teste_atributos <- dados_teste[, 1:8]
teste_rotulos <- dados_teste$diabetes

# Configuração para validação cruzada (usada nos modelos com CV)
ctrl <- trainControl(method = "cv", number = 10)

# Listas para armazenar acurácias e modelos para uso posterior
acuracias <- list()
melhores_modelos <- list()

# --- KNN ---
cat("--- KNN ---\n")
pred_knn1 <- knn(train = treino_atributos, test = teste_atributos, cl = treino_rotulos, k = 1)
pred_knn1 <- factor(pred_knn1, levels = levels(teste_rotulos))
acc_knn1 <- mean(pred_knn1 == teste_rotulos)
matriz_conf_knn1 <- confusionMatrix(pred_knn1, teste_rotulos)
cat(paste("Acurácia KNN (k=1):", round(acc_knn1, 4), "\n"))
acuracias$KNN_k1 <- acc_knn1
melhores_modelos$KNN_k1 <- "knn_1"
print(matriz_conf_knn1$table)

pred_knn5 <- knn(train = treino_atributos, test = teste_atributos, cl = treino_rotulos, k = 5)
pred_knn5 <- factor(pred_knn5, levels = levels(teste_rotulos))
acc_knn5 <- mean(pred_knn5 == teste_rotulos)
matriz_conf_knn5 <- confusionMatrix(pred_knn5, teste_rotulos)
cat(paste("Acurácia KNN (k=5):", round(acc_knn5, 4), "\n"))
acuracias$KNN_k5 <- acc_knn5
melhores_modelos$KNN_k5 <- "knn_5"
print(matriz_conf_knn5$table)

# --- Redes Neurais Artificiais (RNA) ---
cat("\n--- RNA ---\n")
# Fórmula atualizada para 'diabetes ~ .'
modelo_rna_holdout <- nnet(diabetes ~ ., data = dados_treino, size = 10, decay = 0.1, maxit = 1000, trace = FALSE)
pred_rna_holdout <- predict(modelo_rna_holdout, teste_atributos, type = "class")
pred_rna_holdout <- factor(pred_rna_holdout, levels = levels(teste_rotulos))
acc_rna_holdout <- mean(pred_rna_holdout == teste_rotulos)
matriz_conf_rna_holdout <- confusionMatrix(pred_rna_holdout, teste_rotulos)
cat(paste("Acurácia RNA (Hold-out):", round(acc_rna_holdout, 4), "\n"))
acuracias$RNA_holdout <- acc_rna_holdout
melhores_modelos$RNA_holdout <- modelo_rna_holdout
print(matriz_conf_rna_holdout$table)

modelo_rna_cv <- train(diabetes ~ ., data = dados_treino, method = "nnet", trControl = ctrl, tuneGrid = data.frame(size = 5, decay = 0.1), verbose = FALSE)
pred_rna_cv <- predict(modelo_rna_cv, dados_teste, type = "raw")
pred_rna_cv <- factor(pred_rna_cv, levels = levels(teste_rotulos))
acc_rna_cv <- mean(pred_rna_cv == teste_rotulos)
matriz_conf_rna_cv <- confusionMatrix(pred_rna_cv, teste_rotulos)
cat(paste("Acurácia RNA (Cross-validation):", round(acc_rna_cv, 4), "\n"))
acuracias$RNA_CV <- acc_rna_cv
melhores_modelos$RNA_CV <- modelo_rna_cv
print(matriz_conf_rna_cv$table)

# --- Máquina de Vetor de Suporte (SVM) ---
cat("\n--- SVM ---\n")
# Fórmula atualizada para 'diabetes ~ .'
modelo_svm_holdout <- svm(diabetes ~ ., data = dados_treino, kernel = "radial", cost = 10, gamma = 0.1)
pred_svm_holdout <- predict(modelo_svm_holdout, teste_atributos)
pred_svm_holdout <- factor(pred_svm_holdout, levels = levels(teste_rotulos))
acc_svm_holdout <- mean(pred_svm_holdout == teste_rotulos)
matriz_conf_svm_holdout <- confusionMatrix(pred_svm_holdout, teste_rotulos)
cat(paste("Acurácia SVM (Hold-out):", round(acc_svm_holdout, 4), "\n"))
acuracias$SVM_holdout <- acc_svm_holdout
melhores_modelos$SVM_holdout <- modelo_svm_holdout
print(matriz_conf_svm_holdout$table)

modelo_svm_cv <- train(diabetes ~ ., data = dados_treino, method = "svmRadial", trControl = ctrl, tuneGrid = data.frame(C = 10, sigma = 0.1))
pred_svm_cv <- predict(modelo_svm_cv, dados_teste, type = "raw")
pred_svm_cv <- factor(pred_svm_cv, levels = levels(teste_rotulos))
acc_svm_cv <- mean(pred_svm_cv == teste_rotulos)
matriz_conf_svm_cv <- confusionMatrix(pred_svm_cv, teste_rotulos)
cat(paste("Acurácia SVM (Cross-validation):", round(acc_svm_cv, 4), "\n"))
acuracias$SVM_CV <- acc_svm_cv
melhores_modelos$SVM_CV <- modelo_svm_cv
print(matriz_conf_svm_cv$table)

# --- Random Forest ---
cat("\n--- Random Forest ---\n")
# Fórmula atualizada para 'diabetes ~ .'
modelo_rf_holdout <- randomForest(diabetes ~ ., data = dados_treino, mtry = 2, ntree = 500)
pred_rf_holdout <- predict(modelo_rf_holdout, teste_atributos)
pred_rf_holdout <- factor(pred_rf_holdout, levels = levels(teste_rotulos))
acc_rf_holdout <- mean(pred_rf_holdout == teste_rotulos)
matriz_conf_rf_holdout <- confusionMatrix(pred_rf_holdout, teste_rotulos)
cat(paste("Acurácia Random Forest (Hold-out):", round(acc_rf_holdout, 4), "\n"))
acuracias$RF_holdout <- acc_rf_holdout
melhores_modelos$RF_holdout <- modelo_rf_holdout
print(matriz_conf_rf_holdout$table)

mtry_grid <- expand.grid(mtry = 5)
set.seed(2045)
modelo_rf_cv <- train(diabetes ~ ., data = dados_treino, method = "rf", trControl = ctrl, tuneGrid = mtry_grid)
pred_rf_cv <- predict(modelo_rf_cv, dados_teste, type = "raw")
pred_rf_cv <- factor(pred_rf_cv, levels = levels(teste_rotulos))
acc_rf_cv <- mean(pred_rf_cv == teste_rotulos)
matriz_conf_rf_cv <- confusionMatrix(pred_rf_cv, teste_rotulos)
cat(paste("Acurácia Random Forest (Cross-validation com tuning):", round(acc_rf_cv, 4), "\n"))
acuracias$RF_CV <- acc_rf_cv
melhores_modelos$RF_CV <- modelo_rf_cv
print(matriz_conf_rf_cv$table)

# --- Encontrar o melhor modelo e prever novos casos ---
cat("\n--- Sumário dos Resultados ---\n")
resultados <- data.frame(
  Modelo = names(acuracias),
  Acuracia = unlist(acuracias)
)

resultados_ordenados <- resultados[order(resultados$Acuracia, decreasing = TRUE), ]
cat("Acurácias dos modelos (do melhor para o pior):\n")
print(resultados_ordenados)

melhor_modelo_nome <- resultados_ordenados[1, "Modelo"]
cat(paste("\nO melhor modelo é:", melhor_modelo_nome, "com acurácia de", round(max(resultados$Acuracia), 4), "\n"))

# Novos casos para predição (com valores de exemplo baseados no dataset de diabetes)
novos_casos <- data.frame(
  preg0nt = c(6, 1, 8),
  glucose = c(148, 85, 183),
  pressure = c(72, 66, 64),
  triceps = c(35, 29, 20), # Usando 20 no lugar de 0 para um exemplo mais geral
  insulin = c(80, 94, 100), # Usando valores > 0 para exemplos mais gerais
  mass = c(33.6, 26.6, 23.3),
  pedigree = c(0.627, 0.351, 0.672),
  age = c(50, 31, 32)
)

# Normalizar os novos casos com base nos dados de treino originais
atributos_treino_orig <- atributos[indices_treino, ]
min_train <- apply(atributos_treino_orig, 2, min)
max_train <- apply(atributos_treino_orig, 2, max)

# Aplicamos a normalização aos novos casos usando os parâmetros corretos.
novos_casos_norm <- as.data.frame(t(apply(novos_casos, 1, function(x) (x - min_train) / (max_train - min_train + 1e-10))))
colnames(novos_casos_norm) <- colnames(treino_atributos)

# Fazer a predição com o melhor modelo
predicao_novos_casos <- NULL
if (grepl("KNN", melhor_modelo_nome)) {
  k_val <- ifelse(melhor_modelo_nome == "KNN_k1", 1, 5)
  predicao_novos_casos <- knn(train = treino_atributos, test = novos_casos_norm, cl = treino_rotulos, k = k_val)
} else {
  modelo_a_usar <- melhores_modelos[[melhor_modelo_nome]]
  
  if (inherits(modelo_a_usar, "train")) {
    predicao_novos_casos <- predict(modelo_a_usar, novos_casos_norm, type = "raw")
  } else if (inherits(modelo_a_usar, "nnet")) {
    # Para nnet, o tipo 'class' retorna diretamente os rótulos 'pos'/'neg'
    predicao_novos_casos <- predict(modelo_a_usar, novos_casos_norm, type = "class")
  } else {
    predicao_novos_casos <- predict(modelo_a_usar, novos_casos_norm)
  }
}

cat("\nPredições para os novos casos com o modelo de maior acurácia:\n")
print(data.frame(Caso = 1:nrow(novos_casos), Predicao = predicao_novos_casos))