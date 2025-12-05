import os
import numpy as np
from tensorflow.keras.preprocessing.image import load_img, img_to_array, ImageDataGenerator
from sklearn.preprocessing import OneHotEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.regularizers import l2
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
import tensorflow as tf


# 自定义退火Adam优化器（增强版）
class AnnealedAdam(Adam):
    def __init__(self, learning_rate=0.001, beta_1=0.9, beta_2=0.999, epsilon=1e-7, amsgrad=False,
                 T0=1.0, T_min=0.01, anneal_rate=0.99, name='AnnealedAdam', **kwargs):
        super().__init__(learning_rate=learning_rate, beta_1=beta_1, beta_2=beta_2,
                         epsilon=epsilon, amsgrad=amsgrad, name=name, **kwargs)
        self.T = T0  # 当前温度
        self.T0 = T0  # 初始温度
        self.T_min = T_min  # 最小温度
        self.anneal_rate = anneal_rate  # 退火速率
        self.base_learning_rate = learning_rate  # 基础学习率（用于计算当前学习率）
        self.current_base_lr = learning_rate  # 当前基础学习率（会被ReduceLROnPlateau修改）

        # 添加学习率跟踪
        self.learning_rate_tracking = []

    def _resource_apply_dense(self, grad, var, apply_state=None):
        # 计算当前退火后的学习率
        current_lr = self.current_base_lr * self.T

        # 记录学习率
        self.learning_rate_tracking.append(current_lr)

        # 创建临时变量来存储调整后的学习率
        var_device, var_dtype = var.device, var.dtype.base_dtype
        coefficients = ((apply_state or {}).get((var_device, var_dtype))
                        or self._fallback_apply_state(var_device, var_dtype))
        coefficients['lr_t'] = tf.cast(current_lr, var_dtype)

        # 调用父类的应用方法
        return super()._resource_apply_dense(grad, var, apply_state=coefficients)

    def update_base_learning_rate(self, new_lr):
        """更新基础学习率（供ReduceLROnPlateau调用）"""
        self.current_base_lr = new_lr
        self.base_learning_rate = new_lr
        print(f"AnnealedAdam: Base learning rate updated to {new_lr}")

    def get_config(self):
        config = super().get_config()
        config.update({
            'T0': self.T0,
            'T_min': self.T_min,
            'anneal_rate': self.anneal_rate,
        })
        return config

    def update_temperature(self):
        """更新温度"""
        old_T = self.T
        self.T = max(self.T_min, self.T * self.anneal_rate)

        # 计算实际学习率
        actual_lr = self.current_base_lr * self.T

        return old_T, self.T, actual_lr


# 增强版退火回调
class AnnealingCallback(tf.keras.callbacks.Callback):
    def __init__(self, annealed_optimizer):
        super().__init__()
        self.optimizer = annealed_optimizer

    def on_epoch_end(self, epoch, logs=None):
        old_T, new_T, actual_lr = self.optimizer.update_temperature()

        if epoch % 5 == 0 or epoch < 5:  # 每5个epoch打印一次，前5个epoch每次都打印
            print(f"Epoch {epoch}: Temperature: {old_T:.4f} → {new_T:.4f}, "
                  f"Base LR: {self.optimizer.current_base_lr:.6f}, "
                  f"Effective LR: {actual_lr:.6f}")

        # 记录学习率到logs
        if logs is not None:
            logs['lr'] = actual_lr
            logs['temperature'] = new_T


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


def train_annealing_model(model, train_dataset, train_labels, val_dataset, val_labels):
    """训练数据增强+退火模型，优化退火与ReduceLROnPlateau的协同"""
    train_datagen, val_datagen = create_data_generators()

    train_generator = train_datagen.flow(
        train_dataset, train_labels,
        batch_size=64
    )

    val_generator = val_datagen.flow(
        val_dataset, val_labels,
        batch_size=64,
        shuffle=False
    )

    # 优化1：调整退火参数，使其与ReduceLROnPlateau互补
    annealed_adam = AnnealedAdam(
        learning_rate=0.0001,
        T0=1.0,  # 初始温度
        T_min=0.01,  # 最低温度 - 不降得太低，给ReduceLROnPlateau留空间
        anneal_rate=0.99  # 每epoch降温1%
    )

    model.compile(optimizer=annealed_adam, loss='categorical_crossentropy', metrics=['accuracy'])

    annealing_callback = AnnealingCallback(annealed_adam)

    # 优化2：调整ReduceLROnPlateau参数，使其与退火互补
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,  # 学习率减半
        patience=10,  # 增加耐心值
        min_lr=1e-6,  # 设置更小的最小学习率
        verbose=1,
        mode='min'
    )

    # 优化3：添加模型检查点回调
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        'best_annealing_model.h5',
        monitor='val_accuracy',
        save_best_only=True,
        save_weights_only=False,
        mode='max',
        verbose=1
    )

    # 优化4：调整早停策略
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=30,  # 增加耐心值
        restore_best_weights=True,
        verbose=1,
        mode='min'
    )

    # 训练模型
    history = model.fit(
        train_generator,
        steps_per_epoch=len(train_dataset) // 64,
        epochs=200,
        validation_data=val_generator,
        validation_steps=len(val_dataset) // 64,
        callbacks=[annealing_callback, reduce_lr, early_stopping, checkpoint],
        verbose=1
    )

    # 加载最佳模型
    try:
        best_model = tf.keras.models.load_model('best_annealing_model.h5',
                                                custom_objects={'AnnealedAdam': AnnealedAdam})
        print("Loaded best annealing model from checkpoint")
        return best_model, history
    except Exception as e:
        print(f"Could not load best model: {e}. Using final model instead.")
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

    # 使用数据增强和退火优化器训练模型
    print("\n" + "=" * 60)
    print("Training Augmentation + Annealing Model...")
    print("=" * 60)
    trained_model, history = train_annealing_model(model, train_dataset, train_labels, val_dataset, val_labels)

    # 评估训练好的模型
    emotion_labels = {'neutral': 0, 'happy': 1, 'disgust': 2, 'surprise': 3, 'sad': 4}
    evaluate_model(trained_model, history, val_dataset, val_labels, emotion_labels)

    # 保存训练好的模型
    trained_model.save('trained_model_with_augmentation_and_annealed_adam.h5')
    print("Model saved as 'trained_model_with_augmentation_and_annealed_adam.h5'")

    # 删除临时检查点文件
    if os.path.exists('best_annealing_model.h5'):
        os.remove('best_annealing_model.h5')
        print("Temporary checkpoint file removed.")