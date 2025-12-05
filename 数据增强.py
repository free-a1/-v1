import os
import numpy as np
from tensorflow.keras.preprocessing.image import load_img, img_to_array, ImageDataGenerator
from sklearn.preprocessing import OneHotEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.regularizers import l2
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc


def extract_dataset(main_folder, image_size=(48, 48)):
    train_dataset = []
    train_labels = []
    val_dataset = []
    val_labels = []

    # Define a dictionary to map each emotion to a unique label
    emotion_labels = {'neutral': 0, 'happy': 1, 'disgust': 2, 'surprise': 3, 'sad': 4}

    # Loop through emotions in the main folder
    for emotion in emotion_labels:
        train_folder = os.path.join(main_folder, 'train', emotion)
        val_folder = os.path.join(main_folder, 'validation', emotion)
        label = emotion_labels[emotion]

        # Training set
        for filename in os.listdir(train_folder):
            if filename.endswith(('.jpg', '.jpeg', '.png', '.JPG')):
                image_path = os.path.join(train_folder, filename)

                # Load the image using TensorFlow and convert to grayscale
                img = load_img(image_path, color_mode='grayscale', target_size=image_size)
                img_array = img_to_array(img)

                # Normalize the pixel values to the range [0, 1]
                img_array /= 255.0

                # Append the image data and label to the training dataset
                train_dataset.append(img_array)
                train_labels.append(label)

        # Validation set
        for filename in os.listdir(val_folder):
            if filename.endswith(('.jpg', '.jpeg', '.png', '.JPG')):
                image_path = os.path.join(val_folder, filename)

                # Load the image using TensorFlow and convert to grayscale
                img = load_img(image_path, color_mode='grayscale', target_size=image_size)
                img_array = img_to_array(img)

                # Normalize the pixel values to the range [0, 1]
                img_array /= 255.0

                # Append the image data to the validation dataset
                val_dataset.append(img_array)
                val_labels.append(label)

    # Convert datasets to numpy arrays
    train_dataset = np.array(train_dataset)
    train_labels = np.array(train_labels)
    val_dataset = np.array(val_dataset)
    val_labels = np.array(val_labels)

    # One-hot encode the labels
    one_hot_encoder = OneHotEncoder(sparse=False)
    train_labels = one_hot_encoder.fit_transform(train_labels.reshape(-1, 1))
    val_labels = one_hot_encoder.transform(val_labels.reshape(-1, 1))

    return train_dataset, train_labels, val_dataset, val_labels


def create_vggnet16_model(input_shape=(48, 48, 1)):
    model = Sequential()

    # Block 1
    model.add(
        Conv2D(64, (3, 3), activation='relu', padding='same', input_shape=input_shape, kernel_regularizer=l2(0.001)))
    model.add(BatchNormalization())
    model.add(Conv2D(64, (3, 3), activation='relu', padding='same', kernel_regularizer=l2(0.001)))
    model.add(BatchNormalization())
    model.add(MaxPooling2D(pool_size=(2, 2), strides=(2, 2)))

    # Block 2
    model.add(Conv2D(128, (3, 3), activation='relu', padding='same', kernel_regularizer=l2(0.001)))
    model.add(BatchNormalization())
    model.add(Conv2D(128, (3, 3), activation='relu', padding='same', kernel_regularizer=l2(0.001)))
    model.add(BatchNormalization())
    model.add(MaxPooling2D(pool_size=(2, 2), strides=(2, 2)))

    # Block 3
    model.add(Conv2D(256, (3, 3), activation='relu', padding='same', kernel_regularizer=l2(0.001)))
    model.add(BatchNormalization())
    model.add(Conv2D(256, (3, 3), activation='relu', padding='same', kernel_regularizer=l2(0.001)))
    model.add(BatchNormalization())
    model.add(Conv2D(256, (3, 3), activation='relu', padding='same', kernel_regularizer=l2(0.001)))
    model.add(BatchNormalization())
    model.add(MaxPooling2D(pool_size=(2, 2), strides=(2, 2)))

    # Fully connected layers
    model.add(Flatten())
    model.add(Dense(2048, activation='relu', kernel_regularizer=l2(0.001)))
    model.add(Dropout(0.5))

    # Output layer
    model.add(Dense(5, activation='softmax'))

    return model


def create_data_generators():
    # 创建数据增强生成器
    train_datagen = ImageDataGenerator(
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest'  # 移除 rescale=1./255，因为数据已经归一化
    )

    # 验证集数据生成器
    val_datagen = ImageDataGenerator()  # 不进行数据增强

    return train_datagen, val_datagen


def train_augmentation_model(model, train_dataset, train_labels, val_dataset, val_labels):
    # 创建数据生成器
    train_datagen, val_datagen = create_data_generators()

    # 准备数据生成器 - 修正验证集生成器
    train_generator = train_datagen.flow(
        train_dataset, train_labels,
        batch_size=64
    )

    # 验证集不需要数据增强，只进行流程化处理
    val_generator = val_datagen.flow(
        val_dataset, val_labels,
        batch_size=64,
        shuffle=False  # 验证集不需要打乱
    )

    # 编译模型（固定学习率）
    model.compile(
        optimizer=Adam(learning_rate=0.0001),  # 明确设置固定学习率
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    # 回调函数（仅保留早停）
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=20,
        restore_best_weights=True,
        verbose=1
    )

    # 训练模型（移除学习率调整回调）
    history = model.fit(
        train_generator,
        steps_per_epoch=len(train_dataset) // 64,
        epochs=100,
        validation_data=val_generator,
        validation_steps=len(val_dataset) // 64,
        callbacks=[early_stopping]  # 仅保留EarlyStopping
    )

    return model, history


def evaluate_model(model, history, val_dataset, val_labels, emotion_labels):
    # 模型评估
    val_loss, val_accuracy = model.evaluate(val_dataset, val_labels)
    print(f'Validation loss: {val_loss}')
    print(f'Validation accuracy: {val_accuracy}')

    # 预测验证集
    val_predictions = model.predict(val_dataset)
    val_pred_classes = np.argmax(val_predictions, axis=1)
    val_true_classes = np.argmax(val_labels, axis=1)

    # 分类报告
    report = classification_report(val_true_classes, val_pred_classes, target_names=emotion_labels.keys())
    print(report)

    # 混淆矩阵
    conf_matrix = confusion_matrix(val_true_classes, val_pred_classes)
    plt.figure(figsize=(10, 8))
    sns.heatmap(conf_matrix, annot=True, fmt='d', xticklabels=emotion_labels.keys(), yticklabels=emotion_labels.keys())
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.show()

    # ROC曲线和AUC
    plt.figure(figsize=(10, 8))
    for i, emotion in enumerate(emotion_labels.keys()):
        fpr, tpr, _ = roc_curve(val_labels[:, i], val_predictions[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f'{emotion} (AUC = {roc_auc:.2f})')

    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.show()

    # 损失和准确率图像
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Loss Over Time')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.title('Accuracy Over Time')
    plt.legend()

    plt.show()


if __name__ == '__main__':
    # 设置数据集文件夹路径和图像尺寸大小
    main_folder_path = 'dataset'
    image_size = (48, 48)

    # 提取数据集
    print("Loading dataset...")
    train_dataset, train_labels, val_dataset, val_labels = extract_dataset(main_folder_path, image_size=image_size)

    print(f"Training set size: {train_dataset.shape}")
    print(f"Validation set size: {val_dataset.shape}")

    # 使用预定义模型
    model = create_vggnet16_model()

    # 打印模型结构
    model.summary()

    # 使用数据增强训练模型
    print("\n" + "=" * 60)
    print("Training Augmentation Model...")
    print("=" * 60)
    trained_model, history = train_augmentation_model(model, train_dataset, train_labels, val_dataset, val_labels)

    # 评估训练好的模型
    emotion_labels = {'neutral': 0, 'happy': 1, 'disgust': 2, 'surprise': 3, 'sad': 4}
    evaluate_model(trained_model, history, val_dataset, val_labels, emotion_labels)

    # 保存训练好的模型
    trained_model.save('trained_model_with_augmentation.h5')
    print("Model saved as 'trained_model_with_augmentation.h5'")