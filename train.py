import pandas as pd
import numpy as np
import tensorflow as tf


def load_and_preprocess(path: str):
    df = pd.read_csv(path)
    date_time = pd.to_datetime(df.pop('time'), format='%Y-%m-%dT%H:%M')
    # drop unused cols (same as notebook)
    for c in ['weather_code (wmo code)', 'precipitation (mm)']:
        if c in df.columns:
            df.drop(columns=[c], inplace=True)

    # wind vector
    if 'wind_speed_100m (km/h)' in df.columns and 'wind_direction_100m (°)' in df.columns:
        ws = df.pop('wind_speed_100m (km/h)')
        wd = df.pop('wind_direction_100m (°)')
        wd = wd * np.pi / 180
        df['wind_x'] = ws * np.cos(wd)
        df['wind_y'] = ws * np.sin(wd)

    # time features
    timestamp_s = date_time.map(pd.Timestamp.timestamp)
    day = 24 * 60 * 60
    year = 365.2425 * day
    df['Day sin'] = np.sin(timestamp_s * (2 * np.pi / day))
    df['Day cos'] = np.cos(timestamp_s * (2 * np.pi / day))
    df['Year sin'] = np.sin(timestamp_s * (2 * np.pi / year))
    df['Year cos'] = np.cos(timestamp_s * (2 * np.pi / year))

    return df


class WindowGenerator:
    def __init__(self, input_width, label_width, shift, train_df, val_df, test_df, label_columns=None):
        self.train_df = train_df
        self.val_df = val_df
        self.test_df = test_df
        self.label_columns = label_columns
        if label_columns is not None:
            self.label_columns_indices = {name: i for i, name in enumerate(label_columns)}
        self.column_indices = {name: i for i, name in enumerate(train_df.columns)}

        self.input_width = input_width
        self.label_width = label_width
        self.shift = shift
        self.total_window_size = input_width + shift

        self.input_slice = slice(0, input_width)
        self.input_indices = np.arange(self.total_window_size)[self.input_slice]

        self.label_start = self.total_window_size - self.label_width
        self.labels_slice = slice(self.label_start, None)
        self.label_indices = np.arange(self.total_window_size)[self.labels_slice]

    def split_window(self, features):
        inputs = features[:, self.input_slice, :]
        labels = features[:, self.labels_slice, :]
        if self.label_columns is not None:
            labels = tf.stack([labels[:, :, self.column_indices[name]] for name in self.label_columns], axis=-1)

        inputs.set_shape([None, self.input_width, None])
        labels.set_shape([None, self.label_width, None])
        return inputs, labels

    def make_dataset(self, data):
        data = np.array(data, dtype=np.float32)
        ds = tf.keras.utils.timeseries_dataset_from_array(
            data=data,
            targets=None,
            sequence_length=self.total_window_size,
            sequence_stride=1,
            shuffle=True,
            batch_size=32,
        )
        ds = ds.map(self.split_window)
        return ds

    @property
    def train(self):
        return self.make_dataset(self.train_df)

    @property
    def val(self):
        return self.make_dataset(self.val_df)

    @property
    def test(self):
        return self.make_dataset(self.test_df)


def compile_and_fit(model, window, max_epochs=20, patience=2):
    early_stop = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=patience, mode='min')
    model.compile(loss=tf.keras.losses.MeanSquaredError(),
                  optimizer=tf.keras.optimizers.Adam(),
                  metrics=[tf.keras.metrics.MeanAbsoluteError()])
    history = model.fit(window.train, epochs=max_epochs, validation_data=window.val, callbacks=[early_stop])
    return history


def main():
    df = load_and_preprocess('weather_data.csv')
    n = len(df)
    train_df = df[0:int(n * 0.7)]
    val_df = df[int(n * 0.7):int(n * 0.9)]
    test_df = df[int(n * 0.9):]

    num_features = df.shape[1]
    train_mean = train_df.mean()
    train_std = train_df.std()
    train_df = (train_df - train_mean) / train_std
    val_df = (val_df - train_mean) / train_std
    test_df = (test_df - train_mean) / train_std

    label_columns = ['temperature_2m (°C)', 'dew_point_2m (°C)', 'cloud_cover (%)',
                     'et0_fao_evapotranspiration (mm)', 'vapour_pressure_deficit (kPa)', 'surface_pressure (hPa)']

    dense_window = WindowGenerator(input_width=24 * 7, label_width=1, shift=1,
                                   train_df=train_df, val_df=val_df, test_df=test_df, label_columns=label_columns)

    dense_model = tf.keras.Sequential([
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(units=64, activation='relu'),
        tf.keras.layers.Dense(units=64, activation='relu'),
        tf.keras.layers.Dense(units=len(dense_window.label_columns)),
        tf.keras.layers.Reshape([1, -1])
    ])

    compile_and_fit(dense_model, dense_window)

    val_perf = dense_model.evaluate(dense_window.val, return_dict=True)
    test_perf = dense_model.evaluate(dense_window.test, verbose=0, return_dict=True)
    train_perf = dense_model.evaluate(dense_window.train, verbose=0, return_dict=True)

    print('\nPerformance in train (DENSE):', train_perf)
    print('Performance in validation (DENSE):', val_perf)
    print('Performance in test (DENSE):', test_perf)


if __name__ == '__main__':
    main()
