# Stroke prediction - Choose Your Own project
# Load packages (install if missing)
if(!require(tidyverse)) install.packages("tidyverse", repos = "http://cran.us.r-project.org")
if(!require(caret)) install.packages("caret", repos = "http://cran.us.r-project.org")
if(!require(pROC)) install.packages("pROC", repos = "http://cran.us.r-project.org")
if(!require(randomForest)) install.packages("randomForest", repos = "http://cran.us.r-project.org")

# Read the data from GitHub
data_url <- "https://raw.githubusercontent.com/salehsaad1010-s/stroke-prediction/main/healthcare-dataset-stroke-data.csv"
stroke_data <- read.csv(data_url)

# First look
str(stroke_data)
summary(stroke_data)
table(stroke_data$stroke)
# ---- Cleaning ----
# bmi: convert "N/A" text to NA, then to numeric
stroke_data$bmi <- as.numeric(ifelse(stroke_data$bmi == "N/A", NA, stroke_data$bmi))
sum(is.na(stroke_data$bmi))   # how many missing

# Remove the id column (not a predictor)
stroke_data <- stroke_data %>% select(-id)

# Convert text columns to factors
stroke_data <- stroke_data %>%
  mutate(across(c(gender, ever_married, work_type, Residence_type, smoking_status), as.factor),
         hypertension = factor(hypertension, levels = c(0, 1), labels = c("No", "Yes")),
         heart_disease = factor(heart_disease, levels = c(0, 1), labels = c("No", "Yes")),
         stroke = factor(stroke, levels = c(0, 1), labels = c("No", "Yes")))

# Check
str(stroke_data)
table(stroke_data$gender)
table(stroke_data$smoking_status)
# ---- Remove the single "Other" gender row ----
stroke_data <- stroke_data %>% filter(gender != "Other") %>% droplevels()
nrow(stroke_data)   # should be 5109
# ---- Train / test split (80% / 20%) ----
set.seed(1, sample.kind = "Rounding")
test_index <- createDataPartition(stroke_data$stroke, p = 0.2, list = FALSE)
test_set  <- stroke_data[test_index, ]
train_set <- stroke_data[-test_index, ]

# Impute missing bmi using the TRAIN median only (no leakage)
bmi_median <- median(train_set$bmi, na.rm = TRUE)
train_set$bmi[is.na(train_set$bmi)] <- bmi_median
test_set$bmi[is.na(test_set$bmi)]   <- bmi_median

# Check
nrow(train_set); nrow(test_set)
prop.table(table(train_set$stroke))
prop.table(table(test_set$stroke))
# ---- Model 1: Logistic regression ----
ctrl <- trainControl(method = "cv", number = 5, classProbs = TRUE,
                     summaryFunction = twoClassSummary, savePredictions = "final")

set.seed(1, sample.kind = "Rounding")
fit_glm <- train(stroke ~ ., data = train_set, method = "glm",
                 family = "binomial", metric = "ROC", trControl = ctrl)
fit_glm$results   # cross-validated ROC, Sens, Spec on TRAIN

# Evaluate once on the test set
prob_glm <- predict(fit_glm, test_set, type = "prob")$Yes
auc_glm  <- auc(roc(test_set$stroke, prob_glm, levels = c("No", "Yes"), direction = "<"))
auc_glm

pred_glm <- factor(ifelse(prob_glm > 0.5, "Yes", "No"), levels = c("No", "Yes"))
confusionMatrix(pred_glm, test_set$stroke, positive = "Yes")
# ---- Choose threshold on TRAIN cross-validated predictions (Youden) ----
cv_pred <- fit_glm$pred
roc_cv  <- roc(cv_pred$obs, cv_pred$Yes, levels = c("No", "Yes"), direction = "<")
thr_glm <- as.numeric(coords(roc_cv, "best", best.method = "youden",
                             ret = "threshold")$threshold)[1]
thr_glm

# Apply this threshold to the test set (evaluated once)
pred_glm2 <- factor(ifelse(prob_glm > thr_glm, "Yes", "No"), levels = c("No", "Yes"))
cm_glm <- confusionMatrix(pred_glm2, test_set$stroke, positive = "Yes")
cm_glm
cm_glm$byClass[c("Sensitivity", "Specificity", "Precision", "F1")]
# ---- Model 2: Random forest ----
set.seed(1, sample.kind = "Rounding")
fit_rf <- train(stroke ~ ., data = train_set, method = "rf",
                metric = "ROC", trControl = ctrl,
                tuneGrid = data.frame(mtry = c(2, 3, 4, 6)),
                ntree = 300)
fit_rf$results
fit_rf$bestTune

# Threshold from TRAIN cross-validated predictions
cv_rf  <- fit_rf$pred
roc_rf <- roc(cv_rf$obs, cv_rf$Yes, levels = c("No", "Yes"), direction = "<")
thr_rf <- as.numeric(coords(roc_rf, "best", best.method = "youden",
                            ret = "threshold")$threshold)[1]
thr_rf

# Evaluate once on the test set
prob_rf <- predict(fit_rf, test_set, type = "prob")$Yes
auc_rf  <- auc(roc(test_set$stroke, prob_rf, levels = c("No", "Yes"), direction = "<"))
auc_rf

pred_rf <- factor(ifelse(prob_rf > thr_rf, "Yes", "No"), levels = c("No", "Yes"))
cm_rf <- confusionMatrix(pred_rf, test_set$stroke, positive = "Yes")
cm_rf$byClass[c("Sensitivity", "Specificity", "Precision", "F1")]
# ---- Compare models ----
results <- data.frame(
  Model       = c("Logistic regression", "Random forest"),
  AUC         = round(c(as.numeric(auc_glm), as.numeric(auc_rf)), 3),
  Threshold   = round(c(thr_glm, thr_rf), 4),
  Sensitivity = round(unname(c(cm_glm$byClass["Sensitivity"], cm_rf$byClass["Sensitivity"])), 3),
  Specificity = round(unname(c(cm_glm$byClass["Specificity"], cm_rf$byClass["Specificity"])), 3),
  Precision   = round(unname(c(cm_glm$byClass["Precision"],   cm_rf$byClass["Precision"])), 3),
  F1          = round(unname(c(cm_glm$byClass["F1"],          cm_rf$byClass["F1"])), 3)
)
results
# ---- EDA (train set only) ----
# 1) Age distribution by stroke
ggplot(train_set, aes(x = age, fill = stroke)) +
  geom_density(alpha = 0.5) +
  labs(title = "Age distribution by stroke status", x = "Age (years)", y = "Density")

# 2) Glucose level distribution by stroke
ggplot(train_set, aes(x = avg_glucose_level, fill = stroke)) +
  geom_density(alpha = 0.5) +
  labs(title = "Average glucose level by stroke status",
       x = "Average glucose level", y = "Density")

# 3) Stroke rate by hypertension and heart disease
train_set %>%
  pivot_longer(c(hypertension, heart_disease),
               names_to = "condition", values_to = "has_condition") %>%
  group_by(condition, has_condition) %>%
  summarise(stroke_rate = mean(stroke == "Yes"), .groups = "drop") %>%
  ggplot(aes(x = has_condition, y = stroke_rate, fill = has_condition)) +
  geom_col(show.legend = FALSE) +
  facet_wrap(~ condition) +
  scale_y_continuous(labels = scales::percent) +
  labs(title = "Stroke rate by condition", x = "Has condition", y = "Stroke rate")
